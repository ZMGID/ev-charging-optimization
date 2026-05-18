"""OD matrix (AMap distance API) — port from src/od_matrix.py."""

from __future__ import annotations

import math
import os
import time
from typing import Callable, Optional

import pandas as pd
import requests

from core.config import AMAP_HOST, RunConfig, get_amap_key


def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def compute_od_matrix(run_config: RunConfig,
                      progress_cb: Optional[Callable[[str, float], None]] = None,
                      amap_key: Optional[str] = None) -> str:
    key = amap_key or get_amap_key()
    if not key:
        raise RuntimeError("AMAP_KEY missing.")

    df_demand = pd.read_csv(os.path.join(run_config.processed_dir, "demand_points.csv"))
    df_candidate = pd.read_csv(os.path.join(run_config.processed_dir, "candidate_sites.csv"))

    url = f"{AMAP_HOST}/distance"
    od_list = []
    n_cand = len(df_candidate)

    for c_idx, cand in df_candidate.iterrows():
        cand_str = f"{cand['lon']},{cand['lat']}"
        relevant = []
        for d_idx, dem in df_demand.iterrows():
            d_km = _haversine_km(dem["lat"], dem["lon"], cand["lat"], cand["lon"])
            if d_km <= run_config.service_radius_km:
                relevant.append(dem)
            else:
                od_list.append({"Demand_ID": dem["id"], "Candidate_ID": cand["id"],
                                "Distance": 999999, "Duration": 999999})
        if not relevant:
            continue
        for i in range(0, len(relevant), 50):
            batch = relevant[i:i + 50]
            origins = "|".join(f"{d['lon']},{d['lat']}" for d in batch)
            params = {"key": key, "origins": origins, "destination": cand_str, "type": 1}
            for retry in range(3):
                try:
                    res = requests.get(url, params=params, timeout=5)
                    data = res.json()
                    if data["status"] == "1" and "results" in data:
                        for j, r in enumerate(data["results"]):
                            od_list.append({
                                "Demand_ID": batch[j]["id"],
                                "Candidate_ID": cand["id"],
                                "Distance": float(r["distance"]),
                                "Duration": float(r["duration"]),
                            })
                        time.sleep(0.2)
                        break
                    if "limit" in str(data.get("info", "")).lower():
                        time.sleep(2)
                        continue
                    break
                except Exception:
                    time.sleep(1)
        if progress_cb:
            progress_cb(f"OD matrix: {c_idx + 1}/{n_cand} candidates", (c_idx + 1) / n_cand)

    df_od = pd.DataFrame(od_list)
    out = os.path.join(run_config.processed_dir, "od_matrix.csv")
    df_od.to_csv(out, index=False)
    return out
