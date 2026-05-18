"""Bi-objective Z1 / Z2 model — port from src/objectives.py.

Two changes vs. the thesis project:

1. Reads the standardized CSVs from a configurable directory instead of the
   hard-coded ``data/standardized/`` path. The directory is supplied via the
   ``RunConfig`` passed to the constructor.
2. All formerly-module-level ``config.X`` references now read from either
   the ``RunConfig`` instance (per-run knobs) or the ``core.config`` module
   (economic / technical defaults shared across runs).

Behaviour — repair logic, Z1 cost formula, Z2 daily-hour aggregation —
is identical to the thesis. Specifically the repair step mutates the
caller's ``decision_c`` array in place; ``CustomNSGA2`` relies on this.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

from core import config as cfg
from core.config import RunConfig
from core.queueing import calculate_waiting_time


class OptimizationModel:
    def __init__(self, run_config: RunConfig, standardized_dir: Optional[str] = None):
        self.cfg = run_config
        s_dir = standardized_dir or run_config.standardized_dir

        try:
            self.df_demand = pd.read_csv(os.path.join(s_dir, "Do_demand_table.csv"))
            self.df_candidate = pd.read_csv(os.path.join(s_dir, "Cj_candidate_table.csv"))
            self.df_od = pd.read_csv(os.path.join(s_dir, "Dij_od_table.csv"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Standardized data not found under {s_dir}. "
                "Run the data pipeline (data_pipeline.standardize) first."
            ) from exc

        self.n_demands = len(self.df_demand)
        self.n_candidates = len(self.df_candidate)

        self.dist_matrix = self.df_od.pivot(
            index="demand_id", columns="candidate_id", values="distance_km"
        ).fillna(9999).values
        self.time_matrix = self.df_od.pivot(
            index="demand_id", columns="candidate_id", values="time_min"
        ).fillna(9999).values

        self.lambdas = self.df_demand["predicted_lambda"].values
        # Rescale lambdas so daily total matches the user-supplied total_ev_flow
        # (CSV is baked at standardization time using whatever total was active then).
        csv_daily = self.lambdas.sum() * 24
        if csv_daily > 0:
            self.lambdas = self.lambdas * (run_config.total_ev_flow / csv_daily)

        self.fixed_costs = self.df_candidate["fixed_cost"].values
        self.var_costs = self.df_candidate["charger_cost"].values
        self.max_chargers = self.df_candidate["max_chargers"].values

        self.mu = run_config.avg_service_rate

    # ------------------------------------------------------------------
    # Repair
    # ------------------------------------------------------------------
    def repair_solution(self, decision_x, decision_c):
        rc = self.cfg
        x = np.array(decision_x, dtype=int, copy=True)
        c = np.array(decision_c, dtype=int, copy=True)
        c[x == 0] = 0

        coverage_repairs = 0
        data_radius_exceptions = []
        data_radius_repairs = 0

        if cfg.ENFORCE_SERVICE_RADIUS:
            service_radius = rc.service_radius_km
            for i in range(self.n_demands):
                valid_candidates = np.where(self.dist_matrix[i, :] <= service_radius)[0]
                if len(valid_candidates) == 0:
                    data_radius_exceptions.append(i)
                    nearest = int(np.argmin(self.dist_matrix[i, :]))
                    x[nearest] = 1
                    if c[nearest] < rc.min_piles_per_station:
                        c[nearest] = rc.min_piles_per_station
                    data_radius_repairs += 1
                    continue
                open_valid = valid_candidates[x[valid_candidates] == 1]
                if len(open_valid) == 0:
                    nearest = valid_candidates[np.argmin(self.dist_matrix[i, valid_candidates])]
                    x[nearest] = 1
                    if c[nearest] < rc.min_piles_per_station:
                        c[nearest] = rc.min_piles_per_station
                    coverage_repairs += 1

        open_indices = np.where(x == 1)[0]
        if len(open_indices) == 0:
            return {"feasible": False, "reason": "no_open_station", "x": x, "c": c}

        station_demands = {idx: 0.0 for idx in open_indices}
        assignments = np.full(self.n_demands, -1, dtype=int)
        assignment_distances = np.full(self.n_demands, np.nan)
        assignment_times = np.full(self.n_demands, np.nan)
        coverage_ok = True
        data_radius_exception_set = set(data_radius_exceptions)

        for i in range(self.n_demands):
            if cfg.ENFORCE_SERVICE_RADIUS:
                valid_open = open_indices[self.dist_matrix[i, open_indices] <= rc.service_radius_km]
                if len(valid_open) == 0:
                    if i not in data_radius_exception_set:
                        coverage_ok = False
                    valid_open = open_indices
            else:
                valid_open = open_indices
            d_open = self.dist_matrix[i, valid_open]
            closest_global_idx = valid_open[np.argmin(d_open)]
            assignments[i] = closest_global_idx
            assignment_distances[i] = self.dist_matrix[i, closest_global_idx]
            assignment_times[i] = self.time_matrix[i, closest_global_idx]
            station_demands[closest_global_idx] += self.lambdas[i]

        mu = rc.avg_service_rate
        min_piles = rc.min_piles_per_station
        max_piles = rc.max_piles_per_station
        wait_limit_h = rc.max_wait_minutes / 60.0
        wait_repairs = 0
        capacity_limited = []
        max_station_wait_h = 0.0

        for idx in open_indices:
            lam = station_demands[idx]
            c_current = max(int(c[idx]), min_piles)
            c_required = max(int(np.floor(lam / mu)) + 1, min_piles)
            if c_current < c_required:
                wait_repairs += c_required - c_current
                c_current = c_required

            if cfg.ENFORCE_WAIT_TIME_LIMIT:
                while c_current < max_piles:
                    wait_h = calculate_waiting_time(lam, mu, c_current)
                    if wait_h <= wait_limit_h:
                        break
                    c_current += 1
                    wait_repairs += 1

            if c_current > max_piles:
                c_current = max_piles

            wait_h = calculate_waiting_time(lam, mu, c_current)
            max_station_wait_h = max(max_station_wait_h, wait_h)

            if wait_h > 100:
                capacity_limited.append(idx)
            elif cfg.ENFORCE_WAIT_TIME_LIMIT and wait_h > wait_limit_h + 1e-9:
                capacity_limited.append(idx)

            c[idx] = c_current

        c[x == 0] = 0
        feasible = coverage_ok and not capacity_limited

        return {
            "feasible": feasible,
            "reason": "ok" if feasible else "coverage_or_wait_limit",
            "x": x,
            "c": c,
            "open_indices": np.where(x == 1)[0],
            "station_demands": station_demands,
            "assignments": assignments,
            "assignment_distances": assignment_distances,
            "assignment_times": assignment_times,
            "coverage_ok": coverage_ok,
            "coverage_repairs": coverage_repairs,
            "data_radius_exceptions": data_radius_exceptions,
            "data_radius_repairs": data_radius_repairs,
            "wait_repairs": wait_repairs,
            "capacity_limited_stations": capacity_limited,
            "max_station_wait_hours": max_station_wait_h,
        }

    # ------------------------------------------------------------------
    # Objective evaluation
    # ------------------------------------------------------------------
    def _evaluate_repaired(self, decision_x, decision_c):
        rc = self.cfg
        repaired = self.repair_solution(decision_x, decision_c)
        if not repaired.get("feasible", False):
            return None

        x = repaired["x"]
        c = repaired["c"]
        open_indices = repaired["open_indices"]
        station_demands = repaired["station_demands"]

        r = rc.discount_rate
        n = rc.project_years
        crf = (r * (1 + r) ** n) / ((1 + r) ** n - 1)

        total_travel_time = 0.0
        total_wait_time = 0.0
        total_energy_kwh = 0.0
        for i in range(self.n_demands):
            arrival_rate = self.lambdas[i]
            cars_per_day = arrival_rate * 24
            total_travel_time += cars_per_day * (repaired["assignment_times"][i] / 60.0)
            total_energy_kwh += cars_per_day * 30

        mu = rc.avg_service_rate
        station_waits = {}
        station_utilization = {}
        for idx in open_indices:
            lam = station_demands[idx]
            n_piles = c[idx]
            wait_h = calculate_waiting_time(lam, mu, n_piles)
            station_waits[idx] = wait_h
            station_utilization[idx] = lam / (n_piles * mu) if n_piles > 0 else np.inf
            cars_served_day = lam * 24
            total_wait_time += cars_served_day * wait_h

        capex_land = capex_grid = capex_equip = capex_civil = 0.0
        subsidy_total = opex_maint_annual = 0.0
        for idx in open_indices:
            n_p = c[idx]
            capex_land += n_p * rc.land_area_per_pile * rc.land_cost_per_m2
            capex_grid += rc.hv_package_per_station + rc.avg_grid_distance_m * rc.cable_cost_per_meter
            capex_equip += n_p * rc.charger_cost_per_pile
            capex_civil += n_p * rc.civil_cost_per_pile
            subsidy_total += n_p * rc.avg_power_per_pile_kw * rc.subsidy_per_kw
            opex_maint_annual += n_p * rc.charger_cost_per_pile * rc.maintenance_rate

        capex_total = capex_land + capex_grid + capex_equip + capex_civil
        capex_net = capex_total - subsidy_total
        z1 = capex_total * crf + opex_maint_annual - subsidy_total * crf
        z2 = total_travel_time + total_wait_time

        total_daily_cars = self.lambdas.sum() * 24
        repaired.update({
            "Z1": z1, "Z2": z2,
            "total_travel_time_hours": total_travel_time,
            "total_wait_time_hours": total_wait_time,
            "avg_wait_time_minutes": (total_wait_time / total_daily_cars) * 60 if total_daily_cars > 0 else 0,
            "avg_travel_time_minutes": (total_travel_time / total_daily_cars) * 60 if total_daily_cars > 0 else 0,
            "station_waits": station_waits,
            "station_utilization": station_utilization,
            "capex_land": capex_land, "capex_grid": capex_grid,
            "capex_equip": capex_equip, "capex_civil": capex_civil,
            "capex_total": capex_total, "subsidy_total": subsidy_total,
            "capex_net": capex_net, "opex_maint_annual": opex_maint_annual,
        })
        return repaired

    def evaluate(self, decision_x, decision_c):
        result = self._evaluate_repaired(decision_x, decision_c)
        if result is None:
            return 1e15, 1e15
        decision_x[:] = result["x"]
        decision_c[:] = result["c"]
        return result["Z1"], result["Z2"]

    def evaluate_detailed(self, decision_x, decision_c):
        result = self._evaluate_repaired(decision_x, decision_c)
        if result is None:
            return None
        return {
            "total_travel_time_hours": result["total_travel_time_hours"],
            "total_wait_time_hours": result["total_wait_time_hours"],
            "avg_wait_time_minutes": result["avg_wait_time_minutes"],
            "avg_travel_time_minutes": result["avg_travel_time_minutes"],
            "repaired_x": result["x"], "repaired_c": result["c"],
            "assignments": result["assignments"],
            "assignment_distances": result["assignment_distances"],
            "coverage_ok": result["coverage_ok"],
            "coverage_repairs": result["coverage_repairs"],
            "data_radius_exceptions": result["data_radius_exceptions"],
            "data_radius_repairs": result["data_radius_repairs"],
            "wait_repairs": result["wait_repairs"],
            "max_station_wait_minutes": result["max_station_wait_hours"] * 60,
            "station_waits": result["station_waits"],
            "station_utilization": result["station_utilization"],
            "station_demands": result["station_demands"],
            "capex_land": result["capex_land"],
            "capex_grid": result["capex_grid"],
            "capex_equip": result["capex_equip"],
            "capex_civil": result["capex_civil"],
            "capex_total": result["capex_total"],
            "subsidy_total": result["subsidy_total"],
            "capex_net": result["capex_net"],
            "opex_maint_annual": result["opex_maint_annual"],
        }
