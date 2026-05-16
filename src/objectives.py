import pandas as pd
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.queueing import calculate_waiting_time

class OptimizationModel:
    def __init__(self):
        # Load standardized data
        try:
            self.df_demand = pd.read_csv('data/standardized/Do_demand_table.csv')
            self.df_candidate = pd.read_csv('data/standardized/Cj_candidate_table.csv')
            self.df_od = pd.read_csv('data/standardized/Dij_od_table.csv')
        except FileNotFoundError:
             raise FileNotFoundError("Standardized data not found. Run data_standardization.py first.")
        
        self.n_demands = len(self.df_demand)
        self.n_candidates = len(self.df_candidate)
        
        # Pre-process OD matrix for fast lookup
        # Transform OD dataframe to a matrix (rows=demand, cols=candidate)
        # Fill missing with infinity
        self.dist_matrix = self.df_od.pivot(index='demand_id', columns='candidate_id', values='distance_km').fillna(9999).values
        self.time_matrix = self.df_od.pivot(index='demand_id', columns='candidate_id', values='time_min').fillna(9999).values
        
        # Parameters
        self.lambdas = self.df_demand['predicted_lambda'].values # Array of lambda_i
        # 用当前 config 的日总需求重新缩放（CSV 烧死的是生成时的基准值）
        csv_daily = self.lambdas.sum() * 24
        if csv_daily > 0:
            self.lambdas = self.lambdas * (config.TOTAL_EV_FLOW / csv_daily)
        
        # Candidate parameters
        self.fixed_costs = self.df_candidate['fixed_cost'].values
        self.var_costs = self.df_candidate['charger_cost'].values
        self.max_chargers = self.df_candidate['max_chargers'].values

        # Service rate
        self.mu = config.AVG_SERVICE_RATE

    def repair_solution(self, decision_x, decision_c):
        """
        Repair a solution before objective evaluation.

        The logic follows Zhang et al.'s idea of removing unacceptable
        solutions during evaluation: first repair service-radius coverage,
        then increase station capacity until both stability and the
        configured waiting-time limit are satisfied.
        """
        x = np.array(decision_x, dtype=int, copy=True)
        c = np.array(decision_c, dtype=int, copy=True)
        c[x == 0] = 0

        coverage_repairs = 0
        data_radius_exceptions = []
        data_radius_repairs = 0

        if getattr(config, "ENFORCE_SERVICE_RADIUS", False):
            service_radius = config.SERVICE_RADIUS_KM
            for i in range(self.n_demands):
                valid_candidates = np.where(self.dist_matrix[i, :] <= service_radius)[0]
                if len(valid_candidates) == 0:
                    data_radius_exceptions.append(i)
                    nearest = int(np.argmin(self.dist_matrix[i, :]))
                    x[nearest] = 1
                    if c[nearest] < config.MIN_PILES_PER_STATION:
                        c[nearest] = config.MIN_PILES_PER_STATION
                    data_radius_repairs += 1
                    continue

                open_valid = valid_candidates[x[valid_candidates] == 1]
                if len(open_valid) == 0:
                    nearest = valid_candidates[np.argmin(self.dist_matrix[i, valid_candidates])]
                    x[nearest] = 1
                    if c[nearest] < config.MIN_PILES_PER_STATION:
                        c[nearest] = config.MIN_PILES_PER_STATION
                    coverage_repairs += 1

        open_indices = np.where(x == 1)[0]
        if len(open_indices) == 0:
            return {
                "feasible": False,
                "reason": "no_open_station",
                "x": x,
                "c": c,
            }

        station_demands = {idx: 0.0 for idx in open_indices}
        assignments = np.full(self.n_demands, -1, dtype=int)
        assignment_distances = np.full(self.n_demands, np.nan)
        assignment_times = np.full(self.n_demands, np.nan)
        coverage_ok = True
        data_radius_exception_set = set(data_radius_exceptions)

        for i in range(self.n_demands):
            if getattr(config, "ENFORCE_SERVICE_RADIUS", False):
                valid_open = open_indices[self.dist_matrix[i, open_indices] <= config.SERVICE_RADIUS_KM]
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

        mu = config.AVG_SERVICE_RATE
        min_piles = config.MIN_PILES_PER_STATION
        max_piles = config.MAX_PILES_PER_STATION
        wait_limit_h = getattr(config, "MAX_WAIT_TIME_MIN", 15) / 60.0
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

            if getattr(config, "ENFORCE_WAIT_TIME_LIMIT", False):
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
            elif getattr(config, "ENFORCE_WAIT_TIME_LIMIT", False) and wait_h > wait_limit_h + 1e-9:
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

    def _evaluate_repaired(self, decision_x, decision_c):
        repaired = self.repair_solution(decision_x, decision_c)
        if not repaired.get("feasible", False):
            return None

        x = repaired["x"]
        c = repaired["c"]
        open_indices = repaired["open_indices"]
        station_demands = repaired["station_demands"]

        r = config.DISCOUNT_RATE
        n = config.PROJECT_YEARS
        crf = (r * (1 + r)**n) / ((1 + r)**n - 1)

        total_travel_time = 0.0
        total_wait_time = 0.0
        total_energy_kwh = 0.0
        for i in range(self.n_demands):
            arrival_rate = self.lambdas[i]
            cars_per_day = arrival_rate * 24
            total_travel_time += cars_per_day * (repaired["assignment_times"][i] / 60.0)
            total_energy_kwh += cars_per_day * 30

        station_waits = {}
        station_utilization = {}
        for idx in open_indices:
            lam = station_demands[idx]
            n_piles = c[idx]
            wait_h = calculate_waiting_time(lam, config.AVG_SERVICE_RATE, n_piles)
            station_waits[idx] = wait_h
            station_utilization[idx] = lam / (n_piles * config.AVG_SERVICE_RATE) if n_piles > 0 else np.inf
            cars_served_day = lam * 24
            total_wait_time += cars_served_day * wait_h

        capex_land = 0.0
        capex_grid = 0.0
        capex_equip = 0.0
        capex_civil = 0.0
        subsidy_total = 0.0
        opex_maint_annual = 0.0

        for idx in open_indices:
            n_p = c[idx]
            land = n_p * config.LAND_AREA_PER_PILE * config.LAND_COST_PUBLIC_FACILITY
            grid = config.HV_PACKAGE_COST_PER_STATION + config.AVG_GRID_DISTANCE * config.CABLE_COST_PER_METER
            equip = n_p * config.CHARGER_COST_PER_PILE
            civil = n_p * config.CIVIL_COST_PER_PILE
            sub = n_p * config.AVG_POWER_PER_PILE * config.SUBSIDY_BUILD_CITY

            capex_land += land
            capex_grid += grid
            capex_equip += equip
            capex_civil += civil
            subsidy_total += sub
            opex_maint_annual += equip * config.MAINTENANCE_RATE

        capex_total = capex_land + capex_grid + capex_equip + capex_civil
        capex_net = capex_total - subsidy_total
        total_capex_annualized = capex_total * crf
        total_subsidy_annual = subsidy_total * crf
        z1 = total_capex_annualized + opex_maint_annual - total_subsidy_annual
        z2 = total_travel_time + total_wait_time

        total_daily_cars = self.lambdas.sum() * 24
        repaired.update({
            "Z1": z1,
            "Z2": z2,
            "total_travel_time_hours": total_travel_time,
            "total_wait_time_hours": total_wait_time,
            "avg_wait_time_minutes": (total_wait_time / total_daily_cars) * 60 if total_daily_cars > 0 else 0,
            "avg_travel_time_minutes": (total_travel_time / total_daily_cars) * 60 if total_daily_cars > 0 else 0,
            "station_waits": station_waits,
            "station_utilization": station_utilization,
            "capex_land": capex_land,
            "capex_grid": capex_grid,
            "capex_equip": capex_equip,
            "capex_civil": capex_civil,
            "capex_total": capex_total,
            "subsidy_total": subsidy_total,
            "capex_net": capex_net,
            "opex_maint_annual": opex_maint_annual,
        })
        return repaired

    def evaluate(self, decision_x, decision_c):
        """
        Evaluate Z1 and Z2 for a given solution.

        Args:
            decision_x (np.array): Binary array of length M (1 if station open, 0 else).
            decision_c (np.array): Integer array of length M (number of piles).

        Returns:
            tuple: (Z1, Z2)
                   Z1: Total Economic Cost (RMB)
                   Z2: Total Time Cost (Hours) - includes travel + wait
        """
        result = self._evaluate_repaired(decision_x, decision_c)
        if result is None:
            return 1e15, 1e15

        decision_x[:] = result["x"]
        decision_c[:] = result["c"]
        return result["Z1"], result["Z2"]

    def evaluate_detailed(self, decision_x, decision_c):
        """
        Evaluate and return detailed metrics for a given solution.
        Returns a dictionary with Z1, Z2, total_wait, avg_wait, etc.
        """
        result = self._evaluate_repaired(decision_x, decision_c)
        if result is None:
            return None

        return {
            "total_travel_time_hours": result["total_travel_time_hours"],
            "total_wait_time_hours": result["total_wait_time_hours"],
            "avg_wait_time_minutes": result["avg_wait_time_minutes"],
            "avg_travel_time_minutes": result["avg_travel_time_minutes"],
            "repaired_x": result["x"],
            "repaired_c": result["c"],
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
            # 一次性 CAPEX 拆解
            "capex_land": result["capex_land"],
            "capex_grid": result["capex_grid"],
            "capex_equip": result["capex_equip"],
            "capex_civil": result["capex_civil"],
            "capex_total": result["capex_total"],
            "subsidy_total": result["subsidy_total"],
            "capex_net": result["capex_net"],            # 一次性净投资 = 总CAPEX - 建设补贴
            "opex_maint_annual": result["opex_maint_annual"],
        }

if __name__ == "__main__":
    # Test
    model = OptimizationModel()
    
    # Simple test vector
    # Open 5 stations
    x = np.zeros(model.n_candidates, dtype=int)
    c = np.zeros(model.n_candidates, dtype=int)
    
    indices = [0, 1, 2, 3, 4]
    x[indices] = 1
    c[indices] = 10 # 10 piles each
    
    z1, z2 = model.evaluate(x, c)
    print(f"Test Solution (First 5 stations, 10 piles):")
    print(f"Z1 (Cost): {z1:,.2f} RMB")
    print(f"Z2 (Time): {z2:.2f} Hours (System Total / Hour)")
