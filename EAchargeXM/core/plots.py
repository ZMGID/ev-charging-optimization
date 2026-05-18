"""Plotting — Pareto front + 5 representative solutions + 方案 C 选址布局图.

Distilled port of src/analyze_results.py. The basemap is auto-degraded:
prefer AMap static map (with the user's key), else OpenStreetMap tiles
via contextily, else a plain white background.
"""

from __future__ import annotations

import io
import math
import os
import shutil
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from core import config as cfg
from core.config import RunConfig, get_amap_key
from core.objectives import OptimizationModel

plt.rcParams["font.sans-serif"] = [
    # Linux (Debian/Ubuntu with fonts-noto-cjk)
    "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans SC",
    # Windows
    "Microsoft YaHei", "SimHei",
    # macOS
    "PingFang SC", "Heiti TC", "Songti SC", "Arial Unicode MS",
    # Fallback
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid", {"font.sans-serif": plt.rcParams["font.sans-serif"]})


# ---------------------------------------------------------------------------
# basemap
# ---------------------------------------------------------------------------
def _study_bbox(run_config: RunConfig):
    lon0, lat0 = map(float, run_config.center_location.split(","))
    half = run_config.study_area_side_km / 2.0
    dlat = half / 111.0
    dlon = half / (111.0 * math.cos(math.radians(lat0)))
    return lon0 - dlon, lon0 + dlon, lat0 - dlat, lat0 + dlat


def _try_amap_basemap(lon_min, lat_min, lon_max, lat_max, zoom=12):
    key = get_amap_key()
    if not key:
        return None
    params = {
        "location": f"{(lon_min + lon_max) / 2},{(lat_min + lat_max) / 2}",
        "zoom": zoom, "size": "1024*1024", "scale": 2, "key": key,
    }
    try:
        r = requests.get("https://restapi.amap.com/v3/staticmap", params=params, timeout=10)
        if r.status_code == 200:
            return Image.open(io.BytesIO(r.content))
    except Exception:
        return None
    return None


def _try_osm_basemap(ax, lon_min, lat_min, lon_max, lat_max):
    """Fallback: OSM tiles via contextily (no key required)."""
    try:
        import contextily as ctx  # noqa: F401
    except ImportError:
        return False
    try:
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ctx.add_basemap(ax, crs="EPSG:4326", source=ctx.providers.OpenStreetMap.Mapnik,
                        attribution_size=6)
        return True
    except Exception:
        return False


def _add_basemap(ax, run_config: RunConfig, lon_min, lon_max, lat_min, lat_max):
    img = _try_amap_basemap(lon_min, lat_min, lon_max, lat_max)
    if img is not None:
        ax.imshow(img, extent=[lon_min, lon_max, lat_min, lat_max],
                  aspect="auto", alpha=0.64, zorder=0)
        return "amap"
    if _try_osm_basemap(ax, lon_min, lat_min, lon_max, lat_max):
        return "osm"
    return "blank"


# ---------------------------------------------------------------------------
# pareto metrics + representative pick
# ---------------------------------------------------------------------------
def _decision_cols(df):
    return ([c for c in df.columns if c.startswith("x_")],
            [c for c in df.columns if c.startswith("c_")])


def compute_pareto_metrics(run_config: RunConfig) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(run_config.results_dir, "pareto_solutions.csv"))
    model = OptimizationModel(run_config)
    x_cols, c_cols = _decision_cols(df)
    records = []
    for idx, row in df.iterrows():
        x_vec = row[x_cols].values.astype(int)
        c_vec = row[c_cols].values.astype(int)
        details = model.evaluate_detailed(x_vec.copy(), c_vec.copy())
        if details is None:
            continue
        repaired_x = details["repaired_x"]
        repaired_c = details["repaired_c"]
        open_mask = repaired_x == 1
        records.append({
            "Solution_ID": idx,
            "Z1_Cost_Wan": row["Z1_Cost_RMB"] / 1e4,
            "Z2_Time_Hours": row["Z2_Time_Hours"],
            "Capex_Total_Wan": details["capex_total"] / 1e4,
            "Capex_Subsidy_Wan": details["subsidy_total"] / 1e4,
            "Capex_Net_Wan": details["capex_net"] / 1e4,
            "Opex_Maint_Wan_Yr": details["opex_maint_annual"] / 1e4,
            "Avg_Wait_Min": details["avg_wait_time_minutes"],
            "Avg_Travel_Min": details["avg_travel_time_minutes"],
            "Max_Station_Wait_Min": details["max_station_wait_minutes"],
            "Stations": int(repaired_x.sum()),
            "Piles": int(repaired_c[open_mask].sum()),
            "Avg_Piles_Per_Station": float(repaired_c[open_mask].mean()) if open_mask.any() else 0,
        })
    metrics = pd.DataFrame(records)
    metrics.to_csv(os.path.join(run_config.results_dir, "pareto_diagnostics.csv"), index=False)
    return metrics


def pick_representatives(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    cost_span = metrics["Capex_Net_Wan"].max() - metrics["Capex_Net_Wan"].min()
    time_span = metrics["Z2_Time_Hours"].max() - metrics["Z2_Time_Hours"].min()
    metrics = metrics.copy()
    metrics["n_cost"] = 0 if cost_span == 0 else (metrics["Capex_Net_Wan"] - metrics["Capex_Net_Wan"].min()) / cost_span
    metrics["n_time"] = 0 if time_span == 0 else (metrics["Z2_Time_Hours"] - metrics["Z2_Time_Hours"].min()) / time_span

    picks = [
        ("时间优先方案 A", metrics["Z2_Time_Hours"].idxmin()),
        ("服务偏好方案", (0.25 * metrics["n_cost"] + 0.75 * metrics["n_time"]).idxmin()),
        ("均衡折中方案 C", np.sqrt(metrics["n_cost"] ** 2 + metrics["n_time"] ** 2).idxmin()),
        ("成本偏好方案", (0.75 * metrics["n_cost"] + 0.25 * metrics["n_time"]).idxmin()),
        ("成本优先方案 B", metrics["Capex_Net_Wan"].idxmin()),
    ]
    rows, used = [], set()
    for label, idx in picks:
        row = metrics.loc[idx].copy()
        sid = int(row["Solution_ID"])
        if sid in used and label not in ("时间优先方案 A", "成本优先方案 B"):
            continue
        used.add(sid)
        row["方案"] = label
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def plot_pareto_front(run_config: RunConfig, metrics: pd.DataFrame,
                      reps: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(metrics["Capex_Net_Wan"], metrics["Z2_Time_Hours"],
                    c=metrics["Capex_Net_Wan"], cmap="viridis_r",
                    s=55, edgecolor="white", linewidth=0.4)
    if not reps.empty:
        for _, r in reps.iterrows():
            ax.scatter(r["Capex_Net_Wan"], r["Z2_Time_Hours"],
                       s=140, facecolor="none", edgecolor="crimson", linewidth=1.6, zorder=5)
            ax.annotate(str(r["方案"]).split()[0],
                        (r["Capex_Net_Wan"], r["Z2_Time_Hours"]),
                        textcoords="offset points", xytext=(6, 6), fontsize=9, color="crimson")
    fig.colorbar(sc, ax=ax, label="一次性净投资 (万元)")
    ax.set_xlabel("一次性净投资 $Z_1$ (万元,扣建设补贴)")
    ax.set_ylabel("系统日总耗时 $Z_2$ (小时/天)")
    ax.set_title(f"工程可接受 Pareto 前沿: Wq ≤ {cfg.MAX_WAIT_TIME_MIN} min")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(run_config.figures_dir, "pareto_front.png")
    os.makedirs(run_config.figures_dir, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def _draw_capacity_bars(ax, lon, lat, piles, max_piles, lon_span, lat_span):
    levels = max(1, int(math.ceil(piles / 2)))
    max_levels = max(1, int(math.ceil(max_piles / 2)))
    bw = lon_span * 0.0105
    bh = lat_span * 0.0062
    gap = lat_span * 0.0008
    x0 = lon + lon_span * 0.010
    y0 = lat - levels * (bh + gap) / 2
    for k in range(levels):
        alpha = 0.58 + 0.42 * (k + 1) / max_levels
        ax.add_patch(Rectangle((x0, y0 + k * (bh + gap)), bw, bh,
                               facecolor="#1677ff", edgecolor="white",
                               linewidth=0.55, alpha=alpha, zorder=7))


def _draw_station_symbol(ax, lon, lat, lon_span, lat_span):
    iw = lon_span * 0.010
    ih = lat_span * 0.016
    x0, y0 = lon - iw / 2, lat - ih / 2
    ax.add_patch(Rectangle((x0, y0), iw, ih, facecolor="white",
                           edgecolor="white", linewidth=0.4, zorder=8))
    ax.add_patch(Rectangle((x0 + iw * 0.22, y0 + ih * 0.58), iw * 0.56, ih * 0.26,
                           facecolor="#0a8f2a", edgecolor="#0a8f2a",
                           linewidth=0.3, zorder=9))


def plot_solution_layout(run_config: RunConfig, sol_idx: int,
                         label: str = "均衡折中方案 C") -> str:
    df_res = pd.read_csv(os.path.join(run_config.results_dir, "pareto_solutions.csv"))
    df_demand = pd.read_csv(os.path.join(run_config.standardized_dir, "Do_demand_table.csv"))
    df_candidate = pd.read_csv(os.path.join(run_config.standardized_dir, "Cj_candidate_table.csv"))
    model = OptimizationModel(run_config)

    x_cols, c_cols = _decision_cols(df_res)
    sol = df_res.iloc[sol_idx]
    x_vec = sol[x_cols].values.astype(int)
    c_vec = sol[c_cols].values.astype(int)
    details = model.evaluate_detailed(x_vec.copy(), c_vec.copy()) or {}
    x_rep = details.get("repaired_x", x_vec)
    c_rep = details.get("repaired_c", c_vec)
    open_idx = np.where(x_rep == 1)[0]
    selected = df_candidate.iloc[open_idx].copy()
    selected["piles"] = c_rep[open_idx].astype(int)

    lon_min, lon_max, lat_min, lat_max = _study_bbox(run_config)
    lp = (lon_max - lon_min) * 0.025
    tp = (lat_max - lat_min) * 0.025
    lon_min -= lp; lon_max += lp; lat_min -= tp; lat_max += tp
    lon_span = lon_max - lon_min
    lat_span = lat_max - lat_min

    fig, ax = plt.subplots(figsize=(11.2, 10.2))
    ax.set_facecolor("#f7faf9")
    _add_basemap(ax, run_config, lon_min, lon_max, lat_min, lat_max)

    demand_sizes = 18 + 5.5 * df_demand["predicted_lambda"]
    ax.scatter(df_demand["longitude"], df_demand["latitude"],
               s=demand_sizes, c="#e51616", edgecolors="white",
               linewidths=0.45, alpha=0.9, zorder=4)
    ax.scatter(selected["longitude"], selected["latitude"],
               s=520, c="#0a8f2a", edgecolors="white", linewidths=2.0, zorder=6)
    for _, row in selected.iterrows():
        _draw_station_symbol(ax, row["longitude"], row["latitude"], lon_span, lat_span)
        _draw_capacity_bars(ax, row["longitude"], row["latitude"],
                            int(row["piles"]), cfg.MAX_PILES_PER_STATION,
                            lon_span, lat_span)

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_xlabel("经度", fontsize=12)
    ax.set_ylabel("纬度", fontsize=12)
    ax.set_title(f"{label} 的充电站选址与容量配置 (Pareto 解 #{sol_idx})",
                 fontsize=16, pad=12)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.3)

    legend_items = [
        Line2D([0], [0], marker="o", color="none", label="需求节点",
               markerfacecolor="#e51616", markeredgecolor="white", markersize=8),
        Line2D([0], [0], marker="o", color="none", label="充电站",
               markerfacecolor="#0a8f2a", markeredgecolor="white", markersize=12),
        Rectangle((0, 0), 1, 1, facecolor="#1677ff", edgecolor="white",
                  label="容量等级(1格=2个桩)"),
    ]
    ax.legend(handles=legend_items, loc="lower left", framealpha=0.93,
              facecolor="white", edgecolor="#b6d9ef", fontsize=11)

    info = (f"站点 {len(selected)} 座 | 充电桩 {int(selected['piles'].sum())} 个 | "
            f"净投资 {details.get('capex_net', 0) / 1e4:.0f} 万元 | "
            f"Z2 {sol['Z2_Time_Hours']:.0f} h/天")
    ax.text(0.99, 0.015, info, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10.5, color="#1f2933",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      edgecolor="#d8e2ec", alpha=0.92), zorder=10)

    plt.tight_layout()
    out = os.path.join(run_config.figures_dir, "solution_c_layout.png")
    os.makedirs(run_config.figures_dir, exist_ok=True)
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def render_all(run_config: RunConfig) -> dict:
    """Compute metrics + reps + draw pareto + 方案 C 选址图. Returns paths."""
    metrics = compute_pareto_metrics(run_config)
    if metrics.empty or "Capex_Net_Wan" not in metrics.columns:
        raise RuntimeError(
            "本次运行未找到任何工程可接受的 Pareto 解(所有解均触发等待时间/覆盖修复惩罚)。"
            "可能原因:研究区过小导致候选站点不足,或单点充电需求超过 M/M/c 模型容量(最大 20 桩 × μ)。"
            "建议:① 增大研究区边长;② 在高级选项中提高 α 或 P_c;③ 调高单站最大桩数。"
        )
    reps = pick_representatives(metrics)
    reps_path = os.path.join(run_config.results_dir, "representative_solutions.csv")
    if not reps.empty:
        reps.to_csv(reps_path, index=False)

    pareto_png = plot_pareto_front(run_config, metrics, reps)
    sol_c_idx = (
        int(reps.loc[reps["方案"] == "均衡折中方案 C", "Solution_ID"].iloc[0])
        if not reps.empty and (reps["方案"] == "均衡折中方案 C").any()
        else int(metrics["Z2_Time_Hours"].idxmin())
    )
    layout_png = plot_solution_layout(run_config, sol_c_idx)

    return {
        "pareto_front": pareto_png,
        "solution_c_layout": layout_png,
        "representative_solutions_csv": reps_path,
        "diagnostics_csv": os.path.join(run_config.results_dir, "pareto_diagnostics.csv"),
        "solution_c_idx": sol_c_idx,
    }
