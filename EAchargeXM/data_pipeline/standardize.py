"""Standardize the three CSVs the optimizer reads.

Port from src/data_standardization.py.
"""

from __future__ import annotations

import os

import pandas as pd

from core import config as cfg
from core.config import RunConfig


def standardize(run_config: RunConfig) -> dict:
    p = run_config.processed_dir
    df_dem = pd.read_csv(os.path.join(p, "demand_points.csv"))
    df_can = pd.read_csv(os.path.join(p, "candidate_sites.csv"))
    df_od = pd.read_csv(os.path.join(p, "od_matrix.csv"))

    total_weight = df_dem["weight"].sum()
    dem_table = df_dem.copy()
    dem_table["demand_id"] = range(len(dem_table))
    dem_table.rename(columns={"lon": "longitude", "lat": "latitude"}, inplace=True)
    dem_table["poi_type"] = "Mixed Cluster"
    dem_table["description"] = dem_table["id"]
    avg_hourly = run_config.total_ev_flow / 24.0
    dem_table["predicted_lambda"] = dem_table["weight"] / total_weight * avg_hourly
    demand_final = dem_table[["demand_id", "longitude", "latitude", "poi_type",
                              "description", "predicted_lambda"]]

    can_table = df_can.copy()
    can_table["candidate_id"] = range(len(can_table))
    can_table.rename(columns={"lon": "longitude", "lat": "latitude",
                              "type": "poi_type", "name": "description"}, inplace=True)
    fixed_cost = (run_config.hv_package_per_station
                  + run_config.avg_grid_distance_m * run_config.cable_cost_per_meter)
    subsidy = run_config.subsidy_per_kw * run_config.avg_power_per_pile_kw
    can_table["fixed_cost"] = fixed_cost
    can_table["charger_cost"] = (run_config.charger_cost_per_pile
                                 + run_config.civil_cost_per_pile - subsidy)
    can_table["max_chargers"] = run_config.max_piles_per_station
    candidate_final = can_table[["candidate_id", "longitude", "latitude", "poi_type",
                                 "description", "fixed_cost", "charger_cost", "max_chargers"]]

    dem_map = dict(zip(df_dem["id"], dem_table["demand_id"]))
    can_map = dict(zip(df_can["id"], can_table["candidate_id"]))
    od_table = df_od.copy()
    od_table["demand_id"] = od_table["Demand_ID"].map(dem_map)
    od_table["candidate_id"] = od_table["Candidate_ID"].map(can_map)
    od_table["distance_km"] = od_table["Distance"] / 1000.0
    od_table["time_min"] = od_table["Duration"] / 60.0
    od_table.dropna(subset=["demand_id", "candidate_id"], inplace=True)
    od_table["demand_id"] = od_table["demand_id"].astype(int)
    od_table["candidate_id"] = od_table["candidate_id"].astype(int)
    od_final = od_table[["demand_id", "candidate_id", "distance_km", "time_min"]]

    os.makedirs(run_config.standardized_dir, exist_ok=True)
    demand_final.to_csv(os.path.join(run_config.standardized_dir, "Do_demand_table.csv"), index=False)
    candidate_final.to_csv(os.path.join(run_config.standardized_dir, "Cj_candidate_table.csv"), index=False)
    od_final.to_csv(os.path.join(run_config.standardized_dir, "Dij_od_table.csv"), index=False)
    return {"demand_rows": len(demand_final),
            "candidate_rows": len(candidate_final),
            "od_rows": len(od_final)}
