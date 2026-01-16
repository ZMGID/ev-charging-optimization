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
        
        # Candidate parameters
        self.fixed_costs = self.df_candidate['fixed_cost'].values
        self.var_costs = self.df_candidate['charger_cost'].values
        self.max_chargers = self.df_candidate['max_chargers'].values

        # Service rate
        self.mu = config.AVG_SERVICE_RATE
        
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
        # 1. basic validation
        if np.sum(decision_x) == 0:
            return 1e15, 1e15 # Huge penalty
        r = config.DISCOUNT_RATE
        n = config.PROJECT_YEARS
        crf = (r * (1 + r)**n) / ((1 + r)**n - 1)
        
        # 2. Iterate each candidate
        total_capex_annualized = 0
        total_opex_annual = 0
        total_subsidy_annual = 0
        
        open_indices = np.where(decision_x == 1)[0]
        
        # Basic validation: if no stations are open, return a huge penalty
        if len(open_indices) == 0:
            return 1e15, 1e15
        
        for idx in open_indices:
            n_piles = decision_c[idx]
            
            # Constraint Penalty: if x=1 but c=0, heavy penalty
            if n_piles <= 0:
                return 1e15, 1e15
            
            # --- CAPEX ---
            # Land Cost
            # Simplified: Use Commercial price for now or look up type if available in df
            # For robustness, we assume Commercial for city areas.
            # Land Area = n_piles * Area_per_pile (assuming layout matches pile count)
            land_cost = n_piles * config.LAND_AREA_PER_PILE * config.LAND_COST_COMMERCIAL
            
            # Grid Access Cost (Cable + Transformer)
            # Assuming average cable distance
            grid_cost = config.BOX_TRANSFORMER_COST + config.AVG_GRID_DISTANCE * config.CABLE_COST_PER_METER
            
            # Equipment Cost (Piles)
            equip_cost = n_piles * config.CHARGER_COST_PER_PILE
            
            # Civil Cost (Shelter/Foundation)
            civil_cost = n_piles * config.CIVIL_COST_PER_PILE
            
            initial_investment = land_cost + grid_cost + equip_cost + civil_cost
            total_capex_annualized += initial_investment * crf
            
            # --- OPEX ---
            # Maintenance (Snow removal etc)
            maint_cost = equip_cost * config.MAINTENANCE_RATE
            total_opex_annual += maint_cost
            
            # Electricity Cost (calculated below based on demand)
            
            # --- Subsidy ---
            # Construction Subsidy (limit 50% of equipment)
            sub_build = min(n_piles * config.AVG_POWER_PER_PILE * config.SUBSIDY_BUILD_CITY, 0.5 * equip_cost)
            
            # Annualize build subsidy
            total_subsidy_annual += sub_build * crf
            
        # ... Demand Assignment & Z2 Calculation ...
        # (Same logic as before, but accumulating electricity cost and operation subsidy)
        
        total_travel_time = 0
        total_wait_time = 0
        total_energy_kwh = 0 # Annual
        
        # Pre-assign demands to closest open station to check stability
        station_demands = {idx: 0 for idx in open_indices}
        
        # 1. Calculate Demand Distribution (First Pass)
        for i in range(self.n_demands):
            d_vec = self.dist_matrix[i, :] 
            d_open = d_vec[open_indices]
            
            if len(d_open) == 0:
                return 1e15, 1e15
                
            closest_local_idx = np.argmin(d_open)
            closest_global_idx = open_indices[closest_local_idx]
            
            # Add flow
            station_demands[closest_global_idx] += self.lambdas[i]

        # 2. Heuristic Repair & Stability Check
        # For each open station, check if capacity is sufficient. 
        # If not, increase piles (Repair) up to MAX.
        mu = config.AVG_SERVICE_RATE
        min_piles = config.MIN_PILES_PER_STATION
        
        for idx in open_indices:
            lam = station_demands[idx]
            c_current = decision_c[idx]
            
            # Required piles for stability: c * mu > lambda  => c > lambda / mu
            # AND enforce Minimum Scale Constraint (e.g. 5 piles)
            c_stability = int(np.floor(lam / mu)) + 1
            c_required = max(c_stability, min_piles)
            
            # Apply Repair
            if c_current < c_required:
                c_current = c_required
                
            # Cap at Max Piles
            if c_current > config.MAX_PILES_PER_STATION:
                c_current = config.MAX_PILES_PER_STATION 
                # If still unstable (c_max * mu <= lambda), we must penalize
                if c_current * mu <= lam:
                     return 1e15, 1e15 # Hard constraint violation: Demand exceeds Station Capacity
            
            # Write back repaired value (conceptual, for evaluation)
            decision_c[idx] = c_current
            
        # 3. Calculate Objectives with Repaired Decision
        for idx in open_indices:
            n_piles = decision_c[idx]
            
            # --- CAPEX ---
            # Land Cost
            land_cost = n_piles * config.LAND_AREA_PER_PILE * config.LAND_COST_COMMERCIAL
            
            # Grid Access Cost
            grid_cost = config.BOX_TRANSFORMER_COST + config.AVG_GRID_DISTANCE * config.CABLE_COST_PER_METER
            
            # Equipment Cost
            equip_cost = n_piles * config.CHARGER_COST_PER_PILE
            
            # Civil Cost
            civil_cost = n_piles * config.CIVIL_COST_PER_PILE
            
            initial_investment = land_cost + grid_cost + equip_cost + civil_cost
            total_capex_annualized += initial_investment * crf
            
            # --- OPEX ---
            maint_cost = equip_cost * config.MAINTENANCE_RATE
            total_opex_annual += maint_cost
            
            # --- Subsidy ---
            sub_build = min(n_piles * config.AVG_POWER_PER_PILE * config.SUBSIDY_BUILD_CITY, 0.5 * equip_cost)
            total_subsidy_annual += sub_build * crf
            
        # 4. Z2 Calculation (Time Cost)
        total_travel_time = 0
        total_wait_time = 0
        total_energy_kwh = 0 
        
        # Second Pass for Times (could optimize to single pass if careful)
        for i in range(self.n_demands):
            d_vec = self.dist_matrix[i, :] 
            d_open = d_vec[open_indices]
            
            closest_local_idx = np.argmin(d_open)
            closest_global_idx = open_indices[closest_local_idx]
            time_min = self.time_matrix[i, closest_global_idx]
            
            arrival_rate = self.lambdas[i]
            
            cars_per_day = arrival_rate * 24 
            total_travel_time += cars_per_day * (time_min / 60.0)
            
            energy_per_charge = 30 
            total_energy_kwh += cars_per_day * energy_per_charge
            
        # Queueing Analysis
        for idx in open_indices:
            lam = station_demands[idx]
            c = decision_c[idx]
            # mu defined above
            
            wait_h = calculate_waiting_time(lam, mu, c)
            
            # Sanity check: Repair should guarantee stability, but float precision?
            # calculate_waiting_time returns 9999 if unstable.
            if wait_h > 100: 
                 return 1e15, 1e15
                 
            cars_served_day = lam * 24
            total_wait_time += cars_served_day * wait_h
            
        # Final Z2 (Daily Hours)
        Z2 = total_travel_time + total_wait_time
        
        # Final Z1 (Annualized Cost)
        # Add Electricity Cost (Annual)
        annual_energy = total_energy_kwh * 365
        elec_cost_annual = annual_energy * config.AVG_ELEC_PRICE
        
        # Add Operation Subsidy (Annual)
        # Assuming 2-star operation
        op_subsidy_annual = annual_energy * config.SUBSIDY_OP_STAR_2
        
        # Income from Service Fee? (Usually Z1 is net cost)
        # Z1 = Annualized_CAPEX + OPEX - Subsidy - Income?
        # If we minimize Net Cost.
        # Let's include Service Income to see Profitability?
        # Usually optimization minimizes COST. If Income > Cost, Z1 is negative (Profit).
        # To keep it simple and stable for minimization, we can minimize (Cost - Subsidy). 
        # Income from users is "transfer", maybe not system cost.
        # But for investor, it matters.
        # Let's Minimize: Annualized CAPEX + Annual OPEX - Annual Subsidy
        # (Excluding user fees for now to represent Social/Gov perspective, or include if Investor perspective)
        # Re-reading report: "Z1 (Annualized Economic Cost)" usually implies Total Cost of Ownership.
        # Income from fees is revenue.
        # Let's stick to Project Cost (Investment + O&M - Policy Subsidy).
        
        Z1 = total_capex_annualized + total_opex_annual + elec_cost_annual - total_subsidy_annual
        
        return Z1, Z2

    def evaluate_detailed(self, decision_x, decision_c):
        """
        Evaluate and return detailed metrics for a given solution.
        Returns a dictionary with Z1, Z2, total_wait, avg_wait, etc.
        """
        # Reuse evaluation logic (conceptually), but breaks down components.
        # Ideally, refactor 'evaluate' to call this, but to minimize risk, 
        # we will implement a focused version or call evaluate and re-calculate breakdown if performance allows.
        # Since 'evaluate' is optimized for pymoo (returns tuple), this one is for analysis (returns dict).
        
        # 1. basic validation
        if np.sum(decision_x) == 0:
            return None

        # Parameters
        r = config.DISCOUNT_RATE
        n = config.PROJECT_YEARS
        crf = (r * (1 + r)**n) / ((1 + r)**n - 1)
        mu = config.AVG_SERVICE_RATE
        min_piles = config.MIN_PILES_PER_STATION

        # Identify Open Stations
        open_indices = np.where(decision_x == 1)[0]
        
        # --- Assignment & Repair Logic (Must match evaluate) ---
        station_demands = {idx: 0 for idx in open_indices}
        
        # Assign Demand
        for i in range(self.n_demands):
            d_vec = self.dist_matrix[i, :] 
            d_open = d_vec[open_indices]
            closest_local_idx = np.argmin(d_open)
            closest_global_idx = open_indices[closest_local_idx]
            station_demands[closest_global_idx] += self.lambdas[i]
            
        # Repair Capacities
        decision_c_repaired = decision_c.copy()
        
        for idx in open_indices:
            lam = station_demands[idx]
            c_current = decision_c_repaired[idx]
            
            c_stability = int(np.floor(lam / mu)) + 1
            c_required = max(c_stability, min_piles)
            
            if c_current < c_required:
                c_current = c_required
            if c_current > config.MAX_PILES_PER_STATION:
                c_current = config.MAX_PILES_PER_STATION
            
            decision_c_repaired[idx] = c_current

        # --- Calculate Detailed Metrics ---
        total_travel_time = 0
        total_wait_time = 0
        total_energy_kwh = 0
        
        # Travel Time
        for i in range(self.n_demands):
            d_vec = self.dist_matrix[i, :] 
            d_open = d_vec[open_indices]
            closest_local_idx = np.argmin(d_open)
            closest_global_idx = open_indices[closest_local_idx]
            time_min = self.time_matrix[i, closest_global_idx]
            
            arrival_rate = self.lambdas[i]
            cars_per_day = arrival_rate * 24 
            
            total_travel_time += cars_per_day * (time_min / 60.0)
            total_energy_kwh += cars_per_day * 30
            
        # Wait Time
        for idx in open_indices:
            lam = station_demands[idx]
            c = decision_c_repaired[idx]
            wait_h = calculate_waiting_time(lam, mu, c)
            
            # If unstable, wait_h is 9999. Use large but valid number for display or keep as is?
            # Report raw value.
            
            cars_served_day = lam * 24
            total_wait_time += cars_served_day * wait_h

        # Averages
        total_daily_cars = self.lambdas.sum() * 24
        avg_wait_time_h = total_wait_time / total_daily_cars if total_daily_cars > 0 else 0
        avg_travel_time_h = total_travel_time / total_daily_cars if total_daily_cars > 0 else 0
        
        return {
            "total_travel_time_hours": total_travel_time,
            "total_wait_time_hours": total_wait_time,
            "avg_wait_time_minutes": avg_wait_time_h * 60,
            "avg_travel_time_minutes": avg_travel_time_h * 60,
            "repaired_c": decision_c_repaired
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
