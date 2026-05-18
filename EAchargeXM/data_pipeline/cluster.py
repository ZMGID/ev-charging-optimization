"""Cluster demand POIs (KMeans) + spatial-thin candidate POIs.

Port from src/clustering.py — same logic, but no geofence dependency
(geofence relies on OSMnx + Shapely which makes Docker images huge;
the optional name blacklist is folded in instead). Paths come from
``RunConfig``.
"""

from __future__ import annotations

import os
import re

import pandas as pd
from sklearn.cluster import KMeans

from core.config import RunConfig

WATER_NAME_BLACKLIST = re.compile(
    r"(?:桥(?!路|街|村)|码头|渡口|水库|湖(?!南|北|滨)|船坞|水闸|游船|"
    r"江(?:面|心|畔|滩|桥)|河(?:面|心|畔|滩|桥|床))"
)


def _filter_water_names(df: pd.DataFrame) -> pd.DataFrame:
    if "name" not in df.columns:
        return df
    mask = df["name"].astype(str).str.contains(WATER_NAME_BLACKLIST, na=False, regex=True)
    return df[~mask].copy()


def cluster_and_thin(run_config: RunConfig) -> dict:
    raw_dir = run_config.raw_dir
    df_demand = pd.read_csv(os.path.join(raw_dir, "demand_pois.csv"))
    df_candidate = pd.read_csv(os.path.join(raw_dir, "candidate_pois.csv"))

    df_demand = _filter_water_names(df_demand)
    df_candidate = _filter_water_names(df_candidate)

    n_clusters = min(run_config.n_demand_clusters, len(df_demand))
    coords = df_demand[["lon", "lat"]].values
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_demand["cluster"] = km.fit_predict(coords)
    centers = km.cluster_centers_
    weights = df_demand.groupby("cluster").size().values

    df_demand_p = pd.DataFrame([{
        "id": f"D_{i}", "lon": centers[i][0], "lat": centers[i][1],
        "weight": weights[i], "original_count": weights[i],
    } for i in range(n_clusters)])

    df_candidate = df_candidate[~df_candidate["name"].str.contains("出入口|出口|入口|收费站", na=False)]
    selected, forbidden = [], []

    def far_enough(lat, lon, others, thr=0.005):
        return all(not (abs(lat - oy) < thr and abs(lon - ox) < thr) for (oy, ox) in others)

    for idx, row in df_candidate.iterrows():
        if far_enough(row["lat"], row["lon"], forbidden):
            selected.append(idx)
            forbidden.append((row["lat"], row["lon"]))
    df_cand_p = df_candidate.loc[selected]
    df_cand_p = pd.DataFrame([{
        "id": f"C_{i}", "lon": r["lon"], "lat": r["lat"],
        "type": r["type"], "name": r["name"],
    } for i, (_, r) in enumerate(df_cand_p.iterrows())])

    os.makedirs(run_config.processed_dir, exist_ok=True)
    df_demand_p.to_csv(os.path.join(run_config.processed_dir, "demand_points.csv"), index=False)
    df_cand_p.to_csv(os.path.join(run_config.processed_dir, "candidate_sites.csv"), index=False)

    return {"demand_clusters": len(df_demand_p), "candidate_sites": len(df_cand_p)}
