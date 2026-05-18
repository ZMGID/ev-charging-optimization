"""POI collection via AMap (高德) — port from src/data_collection.py.

Compared to the thesis version: paths are taken from ``RunConfig`` instead
of hardcoded ``data/raw/``; the AMap key is read from the environment.
"""

from __future__ import annotations

import math
import os
import time
from typing import Callable, Optional

import pandas as pd
import requests

from core.config import AMAP_HOST, RunConfig, get_amap_key


def _fetch_pois(center: str, radius: int, keywords: str, types: str,
                amap_key: str, max_pages: int = 50):
    url = f"{AMAP_HOST}/place/around"
    all_pois = []
    page = 1
    while page <= max_pages:
        params = {
            "key": amap_key, "location": center, "radius": radius,
            "keywords": keywords, "types": types,
            "offset": 20, "page": page, "extensions": "base",
        }
        try:
            res = requests.get(url, params=params, timeout=10)
            res.raise_for_status()
            data = res.json()
            if data.get("status") == "1":
                pois = data.get("pois") or []
                if not pois:
                    break
                for p in pois:
                    loc = p["location"].split(",")
                    all_pois.append({
                        "id": p["id"], "name": p["name"], "type": p["type"],
                        "typecode": p["typecode"], "address": p.get("address", ""),
                        "lon": float(loc[0]), "lat": float(loc[1]),
                    })
                page += 1
                time.sleep(0.3)
            else:
                break
        except Exception:
            break
    return all_pois


def _build_grid_centers(center_lonlat, side_km, divisions):
    lon0, lat0 = center_lonlat
    half = side_km / 2.0
    cell_km = side_km / divisions
    deg_per_km_lat = 1.0 / 111.0
    deg_per_km_lon = 1.0 / (111.0 * math.cos(math.radians(lat0)))
    centers = []
    for i in range(divisions):
        for j in range(divisions):
            ox = -half + cell_km * (j + 0.5)
            oy = -half + cell_km * (i + 0.5)
            centers.append((lon0 + ox * deg_per_km_lon, lat0 + oy * deg_per_km_lat))
    return centers


def _grid_fetch(run_config: RunConfig, keywords: str, types: str,
                label: str, amap_key: str,
                progress_cb: Optional[Callable[[str, float], None]] = None) -> pd.DataFrame:
    center_lon, center_lat = map(float, run_config.center_location.split(","))
    grid = _build_grid_centers((center_lon, center_lat),
                               run_config.study_area_side_km,
                               run_config.grid_divisions)
    pooled = []
    for idx, (lon, lat) in enumerate(grid):
        center_str = f"{lon:.6f},{lat:.6f}"
        cell_pois = _fetch_pois(center_str, run_config.grid_cell_radius,
                                keywords, types, amap_key)
        pooled.extend(cell_pois)
        if progress_cb:
            progress_cb(f"{label}: {idx + 1}/{len(grid)} cells", (idx + 1) / len(grid))
    if not pooled:
        return pd.DataFrame()
    df = pd.DataFrame(pooled).drop_duplicates(subset=["id"])

    half = run_config.study_area_side_km / 2.0
    deg_lat = half / 111.0
    deg_lon = half / (111.0 * math.cos(math.radians(center_lat)))
    bbox = (center_lon - deg_lon, center_lon + deg_lon,
            center_lat - deg_lat, center_lat + deg_lat)
    df = df[df["lon"].between(bbox[0], bbox[1]) & df["lat"].between(bbox[2], bbox[3])].copy()
    return df


def collect_pois(run_config: RunConfig,
                 progress_cb: Optional[Callable[[str, float], None]] = None,
                 amap_key: Optional[str] = None) -> dict:
    """Collect demand and candidate POIs for the configured study area."""
    key = amap_key or get_amap_key()
    if not key:
        raise RuntimeError("AMAP_KEY missing — set environment variable or configure in UI.")
    os.makedirs(run_config.raw_dir, exist_ok=True)

    df_demand = _grid_fetch(run_config, run_config.demand_keywords,
                            run_config.demand_types, "需求点 POI", key, progress_cb)
    if df_demand.empty:
        raise RuntimeError("No demand POIs returned from AMap (key invalid or area empty?).")
    df_demand["category"] = "demand"
    df_demand.to_csv(os.path.join(run_config.raw_dir, "demand_pois.csv"), index=False)

    df_candidate = _grid_fetch(run_config, run_config.candidate_keywords,
                               run_config.candidate_types, "候选点 POI", key, progress_cb)
    if df_candidate.empty:
        raise RuntimeError("No candidate POIs returned from AMap.")
    df_candidate["category"] = "candidate"
    df_candidate.to_csv(os.path.join(run_config.raw_dir, "candidate_pois.csv"), index=False)

    return {"demand_count": len(df_demand), "candidate_count": len(df_candidate)}
