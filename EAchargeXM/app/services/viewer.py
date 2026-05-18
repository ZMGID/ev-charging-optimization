"""Data access for the interactive viewer.

The viewer needs three pieces of data, served as JSON to the frontend:

1. ``list_solutions(run_id)`` — every Pareto solution's id, Z1/Z2, capex breakdown,
   wait time, station/pile counts. Used to render the scatter plot and the dropdown.
2. ``solution_detail(run_id, idx)`` — KPI cards + map data (selected stations + their
   piles + per-demand-point assignment to closest open station). Used when the user
   picks a different solution.

Both functions operate on a ``RunConfig`` resolved by ``run_id``:
- ``jilin_demo`` (the bundled showcase)
- any other UUID-style id created by a real run

A small LRU cache avoids re-instantiating ``OptimizationModel`` per request.
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import numpy as np
import pandas as pd

from app.services import demo
from core.config import RunConfig, jilin_default
from core.objectives import OptimizationModel


def resolve_run_config(run_id: str) -> RunConfig:
    if run_id == demo.DEMO_RUN_ID:
        return demo.get_demo_config()
    # Real run — reconstruct minimally; we only need paths.
    cfg = jilin_default(output_root=f"runs/{run_id}")
    cfg.run_id = run_id
    return cfg


@functools.lru_cache(maxsize=8)
def _get_model(run_id: str) -> OptimizationModel:
    cfg = resolve_run_config(run_id)
    return OptimizationModel(cfg)


@functools.lru_cache(maxsize=8)
def _get_pareto_df(run_id: str) -> pd.DataFrame:
    cfg = resolve_run_config(run_id)
    return pd.read_csv(os.path.join(cfg.results_dir, "pareto_solutions.csv"))


def _decision_cols(df: pd.DataFrame):
    return ([c for c in df.columns if c.startswith("x_")],
            [c for c in df.columns if c.startswith("c_")])


def list_solutions(run_id: str, z2_cutoff: float = 5000.0) -> dict:
    """Return a list of solutions with summary metrics for the scatter+dropdown."""
    df = _get_pareto_df(run_id).copy()
    df["Solution_ID"] = df.index
    model = _get_model(run_id)
    x_cols, c_cols = _decision_cols(df)

    items = []
    for sid, row in df.iterrows():
        if row["Z2_Time_Hours"] > z2_cutoff:
            continue
        x_vec = row[x_cols].values.astype(int)
        c_vec = row[c_cols].values.astype(int)
        details = model.evaluate_detailed(x_vec.copy(), c_vec.copy())
        if details is None:
            continue
        repaired_x = details["repaired_x"]
        repaired_c = details["repaired_c"]
        open_mask = repaired_x == 1
        items.append({
            "id": int(sid),
            "z1_wan": float(row["Z1_Cost_RMB"]) / 1e4,
            "z2_hours": float(row["Z2_Time_Hours"]),
            "capex_net_wan": details["capex_net"] / 1e4,
            "capex_total_wan": details["capex_total"] / 1e4,
            "capex_subsidy_wan": details["subsidy_total"] / 1e4,
            "opex_maint_wan_yr": details["opex_maint_annual"] / 1e4,
            "avg_wait_min": details["avg_wait_time_minutes"],
            "avg_travel_min": details["avg_travel_time_minutes"],
            "stations": int(repaired_x.sum()),
            "piles": int(repaired_c[open_mask].sum()),
            "avg_piles": float(repaired_c[open_mask].mean()) if open_mask.any() else 0.0,
        })

    if not items:
        return {"items": [], "reps": []}

    df_items = pd.DataFrame(items)
    cost_span = df_items["capex_net_wan"].max() - df_items["capex_net_wan"].min()
    time_span = df_items["z2_hours"].max() - df_items["z2_hours"].min()
    n_cost = 0 if cost_span == 0 else (df_items["capex_net_wan"] - df_items["capex_net_wan"].min()) / cost_span
    n_time = 0 if time_span == 0 else (df_items["z2_hours"] - df_items["z2_hours"].min()) / time_span

    rep_pickers = [
        ("A", "时间优先", df_items["z2_hours"].idxmin()),
        ("B", "成本优先", df_items["capex_net_wan"].idxmin()),
        ("C", "均衡折中", np.sqrt(n_cost ** 2 + n_time ** 2).idxmin()),
    ]
    reps = []
    seen = set()
    for code, label, idx in rep_pickers:
        sid = int(df_items.loc[idx, "id"])
        if sid in seen:
            continue
        seen.add(sid)
        reps.append({"code": code, "label": label, "solution_id": sid})

    return {"items": items, "reps": reps}


def solution_detail(run_id: str, sol_idx: int) -> Optional[dict]:
    """Return KPI cards + map payload (stations + per-demand assignment) for one solution."""
    df = _get_pareto_df(run_id)
    if sol_idx < 0 or sol_idx >= len(df):
        return None

    model = _get_model(run_id)
    cfg = resolve_run_config(run_id)
    x_cols, c_cols = _decision_cols(df)
    row = df.iloc[sol_idx]
    x_vec = row[x_cols].values.astype(int)
    c_vec = row[c_cols].values.astype(int)
    details = model.evaluate_detailed(x_vec.copy(), c_vec.copy())
    if details is None:
        return None

    repaired_x = details["repaired_x"]
    repaired_c = details["repaired_c"]
    open_idx = np.where(repaired_x == 1)[0]
    open_set = set(open_idx.tolist())

    df_can = pd.read_csv(os.path.join(cfg.standardized_dir, "Cj_candidate_table.csv"))
    df_dem = pd.read_csv(os.path.join(cfg.standardized_dir, "Do_demand_table.csv"))

    stations = []
    for cid in open_idx:
        cand_row = df_can.iloc[int(cid)]
        wait_h = float(details["station_waits"].get(int(cid), 0))
        util = float(details["station_utilization"].get(int(cid), 0))
        stations.append({
            "id": int(cid),
            "lon": float(cand_row["longitude"]),
            "lat": float(cand_row["latitude"]),
            "name": str(cand_row.get("description", f"站 {cid}")),
            "piles": int(repaired_c[cid]),
            "wait_min": wait_h * 60.0,
            "utilization": util,
            "lambda_h": float(details["station_demands"].get(int(cid), 0)),
        })

    assignments = details["assignments"]
    demands = []
    for did, drow in df_dem.iterrows():
        assigned = int(assignments[did]) if did < len(assignments) else -1
        if assigned not in open_set:
            assigned = -1
        demands.append({
            "id": int(did),
            "lon": float(drow["longitude"]),
            "lat": float(drow["latitude"]),
            "lambda_h": float(drow["predicted_lambda"]),
            "assigned": assigned,
        })

    return {
        "id": sol_idx,
        "z1_wan": float(row["Z1_Cost_RMB"]) / 1e4,
        "z2_hours": float(row["Z2_Time_Hours"]),
        "kpi": {
            "capex_net_wan": details["capex_net"] / 1e4,
            "capex_total_wan": details["capex_total"] / 1e4,
            "capex_subsidy_wan": details["subsidy_total"] / 1e4,
            "opex_maint_wan_yr": details["opex_maint_annual"] / 1e4,
            "avg_wait_min": details["avg_wait_time_minutes"],
            "avg_travel_min": details["avg_travel_time_minutes"],
            "max_wait_min": details["max_station_wait_minutes"],
            "stations": int(repaired_x.sum()),
            "piles": int(repaired_c[open_idx].sum()),
            "avg_piles": float(repaired_c[open_idx].mean()) if len(open_idx) else 0.0,
        },
        "stations": stations,
        "demands": demands,
    }
