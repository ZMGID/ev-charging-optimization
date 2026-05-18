"""Demo mode — load the bundled Jilin City results without re-running.

We pre-render figures on first access (cached in runs/jilin_demo/) so the
landing page is fast. If the demo has already been rendered, just read
the existing files.
"""

from __future__ import annotations

import os
import shutil

from core.config import RunConfig, jilin_default
from core import plots

DEMO_RUN_ID = "jilin_demo"
EXAMPLES_DIR = "examples/jilin"


def _examples_path(*parts) -> str:
    return os.path.join(EXAMPLES_DIR, *parts)


def get_demo_config() -> RunConfig:
    cfg = jilin_default(output_root=f"runs/{DEMO_RUN_ID}")
    cfg.run_id = DEMO_RUN_ID
    return cfg


def _seed_demo_run_dir(cfg: RunConfig) -> None:
    cfg.ensure_dirs()
    pairs = [
        ("standardized/Do_demand_table.csv", cfg.standardized_dir),
        ("standardized/Cj_candidate_table.csv", cfg.standardized_dir),
        ("standardized/Dij_od_table.csv", cfg.standardized_dir),
        ("results/pareto_solutions.csv", cfg.results_dir),
        ("processed/demand_points.csv", cfg.processed_dir),
        ("processed/candidate_sites.csv", cfg.processed_dir),
        ("processed/od_matrix.csv", cfg.processed_dir),
    ]
    for src_rel, dst_dir in pairs:
        src = _examples_path(src_rel)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))


def ensure_demo_rendered() -> dict:
    """Make sure the bundled demo data has its figures rendered.

    Returns the paths of the pareto front and 方案 C layout images.
    """
    cfg = get_demo_config()
    pareto_png = os.path.join(cfg.figures_dir, "pareto_front.png")
    layout_png = os.path.join(cfg.figures_dir, "solution_c_layout.png")

    if not (os.path.exists(pareto_png) and os.path.exists(layout_png)):
        _seed_demo_run_dir(cfg)
        artefacts = plots.render_all(cfg)
        pareto_png = artefacts["pareto_front"]
        layout_png = artefacts["solution_c_layout"]

    return {
        "config": cfg,
        "pareto_png": pareto_png,
        "layout_png": layout_png,
        "pareto_csv": os.path.join(cfg.results_dir, "pareto_solutions.csv"),
        "representative_csv": os.path.join(cfg.results_dir, "representative_solutions.csv"),
        "diagnostics_csv": os.path.join(cfg.results_dir, "pareto_diagnostics.csv"),
    }
