"""Job manager — runs the full pipeline as a background task,
exposes a thread-safe progress snapshot to the web layer.

Each job lives in memory keyed by a UUID. Progress has three levels:

  stage   — "collect" | "cluster" | "od" | "standardize" | "solve" | "plot"
  step    — short human-readable status line
  percent — 0..1 (best-effort, mostly the long stages)

The FastAPI layer just reads ``JOB_STORE.get(job_id)`` from the polling
endpoint. No DB, no Redis — fine for a defense demo on one server.
"""

from __future__ import annotations

import os
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional

from core.config import RunConfig
from core.solver import solve
from core import plots
from data_pipeline import collect, cluster, od_matrix, standardize


# Files we're willing to surface to evaluators. Other files under runs/<id>/
# (e.g. transient caches) stay hidden so the panel stays readable.
TRACKED_SUBDIRS = ["raw", "processed", "standardized", "results", "figures"]
SUBDIR_LABELS = {
    "raw":          "① POI 原始抓取",
    "processed":    "② 聚类与 OD",
    "standardized": "③ 标准化三表",
    "results":      "④ Pareto 解集",
    "figures":      "⑤ 可视化输出",
}


def list_run_files(run_id: str) -> List[dict]:
    """Snapshot of files written under runs/<run_id>/ — newest-first per subdir.

    Returns ``[{"section": "...", "files": [{"name": ..., "size": "12 KB",
    "rel_url": "/file/<id>/<kind>/<name>", "mtime": ...}, ...]}]``.
    Empty subdirs are omitted entirely.

    Note: the file list key is ``files``, not ``items`` — Jinja2 resolves
    ``foo.items`` as the dict method first, hiding the data.
    """
    root = Path("runs") / run_id
    out: List[dict] = []
    if not root.exists():
        return out
    for sub in TRACKED_SUBDIRS:
        sd = root / sub
        if not sd.is_dir():
            continue
        files = []
        for p in sorted(sd.iterdir(), key=lambda x: x.name):
            if not p.is_file() or p.name.startswith("."):
                continue
            stat = p.stat()
            files.append({
                "name": p.name,
                "size": _fmt_size(stat.st_size),
                "mtime": stat.st_mtime,
                "rel_url": f"/file/{run_id}/{sub}/{p.name}",
            })
        if files:
            out.append({
                "key": sub,
                "label": SUBDIR_LABELS.get(sub, sub),
                "files": files,
            })
    return out


def _fmt_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / 1024 / 1024:.1f} MB"


STAGES = [
    ("collect", "采集 POI", 0.05, 0.20),
    ("cluster", "K-Means 聚类 / 候选抽稀", 0.20, 0.25),
    ("od", "高德 OD 矩阵", 0.25, 0.55),
    ("standardize", "数据标准化", 0.55, 0.58),
    ("solve", "NSGA-II 多目标优化", 0.58, 0.92),
    ("plot", "渲染 Pareto + 选址图", 0.92, 1.00),
]


@dataclass
class JobState:
    job_id: str
    config: RunConfig
    stage: str = "queued"
    step: str = "等待启动"
    percent: float = 0.0
    done: bool = False
    error: Optional[str] = None
    pareto_csv: Optional[str] = None
    pareto_png: Optional[str] = None
    layout_png: Optional[str] = None
    representative_csv: Optional[str] = None
    solution_c_idx: Optional[int] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None

    def to_view(self) -> dict:
        d = asdict(self)
        d["config"] = self.config.to_dict()
        return d


class JobStore:
    def __init__(self):
        self._lock = threading.RLock()
        self._jobs: Dict[str, JobState] = {}

    def create(self, config: RunConfig) -> JobState:
        with self._lock:
            jid = uuid.uuid4().hex[:12]
            config.run_id = jid
            config.output_root = f"runs/{jid}"
            config.ensure_dirs()
            st = JobState(job_id=jid, config=config)
            self._jobs[jid] = st
            return st

    def get(self, jid: str) -> Optional[JobState]:
        with self._lock:
            return self._jobs.get(jid)

    def list(self):
        with self._lock:
            return sorted(self._jobs.values(), key=lambda s: s.started_at, reverse=True)

    def update(self, jid: str, **kw) -> None:
        with self._lock:
            st = self._jobs.get(jid)
            if not st:
                return
            for k, v in kw.items():
                setattr(st, k, v)


JOB_STORE = JobStore()


def _stage_progress_fn(store: JobStore, jid: str, stage_key: str):
    """Return a callback (msg, pct_within_stage) -> updates JobState."""
    start, end = next((s, e) for k, _, s, e in STAGES if k == stage_key)

    def cb(msg: str, pct_within_stage: float):
        pct_within_stage = max(0.0, min(1.0, pct_within_stage))
        store.update(jid, stage=stage_key, step=msg,
                     percent=start + (end - start) * pct_within_stage)

    return cb


def _nsga2_cb(store: JobStore, jid: str):
    start, end = next((s, e) for k, _, s, e in STAGES if k == "solve")

    def cb(gen: int, total: int, best_z1: float):
        pct = gen / total
        store.update(jid, stage="solve",
                     step=f"NSGA-II 第 {gen}/{total} 代 (best Z1 = {best_z1:,.0f})",
                     percent=start + (end - start) * pct)

    return cb


def run_pipeline(jid: str) -> None:
    """Long-running pipeline. Designed to run on a background thread.

    If we have cached raw + processed data for this exact (city, center,
    side) tuple, we skip the two AMap-bound stages (collect, od) and jump
    straight to standardization. The user's economic / queueing params
    still take effect because standardize → solve always re-runs.
    """
    from app.services import cache as data_cache

    st = JOB_STORE.get(jid)
    if not st:
        return
    rc = st.config
    try:
        if data_cache.is_cached(rc):
            # Don't yank the progress bar to 55% — that feels broken.
            # Walk through the same stages the un-cached path uses, just
            # with tiny sleeps so the user sees the steps animate. Each
            # sleep slightly longer than the HTMX poll interval (~800ms)
            # so every state gets at least one render on the client.
            JOB_STORE.update(jid, stage="collect",
                             step="🚀 命中缓存 · 读取 POI 数据...", percent=0.06)
            time.sleep(0.9)
            data_cache.restore_to_run(rc)
            for pct, msg in [(0.12, "读取候选 POI..."),
                             (0.18, "POI 加载完成 ✓")]:
                JOB_STORE.update(jid, stage="collect", step=msg, percent=pct)
                time.sleep(0.9)

            JOB_STORE.update(jid, stage="cluster",
                             step="复用聚类与抽稀结果...", percent=0.22)
            time.sleep(0.9)
            JOB_STORE.update(jid, stage="cluster",
                             step="K-Means 聚类已就绪 ✓", percent=0.25)
            time.sleep(0.9)

            JOB_STORE.update(jid, stage="od",
                             step="复用 OD 矩阵 (高德距离 API 缓存)...", percent=0.30)
            time.sleep(0.9)
            for pct, msg in [(0.40, "OD 矩阵加载 ~50%"),
                             (0.50, "OD 矩阵加载 ~90%"),
                             (0.55, "OD 矩阵就绪 ✓")]:
                JOB_STORE.update(jid, stage="od", step=msg, percent=pct)
                time.sleep(0.9)
        else:
            JOB_STORE.update(jid, stage="collect", step="采集 POI 数据...", percent=0.05)
            collect.collect_pois(rc, progress_cb=_stage_progress_fn(JOB_STORE, jid, "collect"))

            JOB_STORE.update(jid, stage="cluster", step="K-Means 聚类 / 候选抽稀", percent=0.20)
            cluster.cluster_and_thin(rc)

            JOB_STORE.update(jid, stage="od", step="计算高德 OD 矩阵...", percent=0.25)
            od_matrix.compute_od_matrix(rc, progress_cb=_stage_progress_fn(JOB_STORE, jid, "od"))

            # New data just gathered — persist it so future runs hit the cache.
            data_cache.save_from_run(rc)

        JOB_STORE.update(jid, stage="standardize", step="标准化三表", percent=0.55)
        standardize.standardize(rc)

        JOB_STORE.update(jid, stage="solve", step="NSGA-II 启动...", percent=0.58)
        pareto_csv = solve(rc, progress_cb=_nsga2_cb(JOB_STORE, jid))

        JOB_STORE.update(jid, stage="plot", step="渲染 Pareto + 选址图...", percent=0.93)
        artefacts = plots.render_all(rc)

        JOB_STORE.update(
            jid, stage="done", step="完成", percent=1.0, done=True,
            pareto_csv=pareto_csv,
            pareto_png=artefacts["pareto_front"],
            layout_png=artefacts["solution_c_layout"],
            representative_csv=artefacts["representative_solutions_csv"],
            solution_c_idx=artefacts["solution_c_idx"],
            finished_at=time.time(),
        )
    except Exception as exc:
        JOB_STORE.update(
            jid, stage="error", step=f"错误: {exc}",
            done=True, error=f"{exc}\n{traceback.format_exc()}",
            finished_at=time.time(),
        )


def start_job(config: RunConfig) -> JobState:
    st = JOB_STORE.create(config)
    t = threading.Thread(target=run_pipeline, args=(st.job_id,), daemon=True)
    t.start()
    return st
