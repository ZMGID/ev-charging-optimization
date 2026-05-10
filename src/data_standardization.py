import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def standardize_data():
    print("Standardizing data...")
    
    # 1. Load existing processed data
    try:
        df_dem_raw = pd.read_csv('data/processed/demand_points.csv')
        df_can_raw = pd.read_csv('data/processed/candidate_sites.csv')
        df_od_raw = pd.read_csv('data/processed/od_matrix.csv')
    except FileNotFoundError:
        print("Error: Processed data not found.")
        return

    # 2. Standardize Demand Table (Table 1)
    # predicted_lambda = TOTAL_EV_FLOW * (weight / total_weight)
    total_weight = df_dem_raw['weight'].sum()
    print(f"Total Weight: {total_weight}, Total Flow: {config.TOTAL_EV_FLOW}")
    
    dem_table = df_dem_raw.copy()
    dem_table['demand_id'] = range(len(dem_table)) # Integer ID 0..N
    dem_table.rename(columns={'lon': 'longitude', 'lat': 'latitude'}, inplace=True)
    dem_table['poi_type'] = "Mixed Cluster" # Default
    dem_table['description'] = dem_table['id'] # original char ID
    
    # Calculate Lambda (Daily requests, convert to hourly? 
    # User said predicted_lambda is "cars/hour" in Table 1 example (2.5). 
    # config.TOTAL_EV_FLOW is daily (6328). 
    # Assuming uniform distribution over say 12 hours peak or 24 hours?
    # Or maybe TOTAL_EV_FLOW is already hourly?
    # User prompt: "Total daily demand = 6328 times/day". 
    # Example table row says "Predicted Lambda = 2.5 (cars/hour)".
    # Let's assume average hourly rate: 6328 / 24hrs approx 263/hr total.
    # We will distribute this 263/hr among nodes.
    
    avg_hourly_total = config.TOTAL_EV_FLOW / 24.0 # Or maybe operational hours?
    # Let's use 24h for now unless specified.
    
    dem_table['predicted_lambda'] = (dem_table['weight'] / total_weight) * avg_hourly_total
    
    # Select columns
    demand_final = dem_table[['demand_id', 'longitude', 'latitude', 'poi_type', 'description', 'predicted_lambda']]
    
    # 3. Standardize Candidate Table (Table 2)
    can_table = df_can_raw.copy()
    can_table['candidate_id'] = range(len(can_table)) # Integer ID 0..M
    can_table.rename(columns={'lon': 'longitude', 'lat': 'latitude', 'type': 'poi_type', 'name': 'description'}, inplace=True)
    
    # Calculate derived costs
    # Fixed Cost per Station = HV Package (站内高压侧) + Grid Access (站外接入电缆 * 距离)
    calculated_fixed_cost = config.HV_PACKAGE_COST_PER_STATION + (config.AVG_GRID_DISTANCE * config.CABLE_COST_PER_METER)
    
    # Variable Cost per Pile = (Equipment + Civil) - Subsidy
    # Subsidy is 300 Yuan/kW * 120kW = 36000
    construction_subsidy = config.SUBSIDY_BUILD_CITY * config.AVG_POWER_PER_PILE
    calculated_charger_cost = config.CHARGER_COST_PER_PILE + config.CIVIL_COST_PER_PILE - construction_subsidy
    
    can_table['fixed_cost'] = calculated_fixed_cost
    can_table['charger_cost'] = calculated_charger_cost
    can_table['max_chargers'] = config.MAX_PILES_PER_STATION
    
    candidate_final = can_table[['candidate_id', 'longitude', 'latitude', 'poi_type', 'description', 'fixed_cost', 'charger_cost', 'max_chargers']]

    # 4. Standardize OD Matrix (Table 3)
    # Need to map old IDs to new Integer IDs
    # Create mappers
    dem_id_map = dict(zip(df_dem_raw['id'], dem_table['demand_id']))
    can_id_map = dict(zip(df_can_raw['id'], can_table['candidate_id']))
    
    od_table = df_od_raw.copy()
    # Map IDs
    od_table['demand_id'] = od_table['Demand_ID'].map(dem_id_map)
    od_table['candidate_id'] = od_table['Candidate_ID'].map(can_id_map)
    
    # Unit Conversion
    # Distance: meters -> km
    od_table['distance_km'] = od_table['Distance'] / 1000.0
    # Time: seconds -> minutes
    od_table['time_min'] = od_table['Duration'] / 60.0
    
    # Handle missing/nan if any mapping failed (shouldn't happen)
    od_table.dropna(subset=['demand_id', 'candidate_id'], inplace=True)
    od_table['demand_id'] = od_table['demand_id'].astype(int)
    od_table['candidate_id'] = od_table['candidate_id'].astype(int)
    
    od_final = od_table[['demand_id', 'candidate_id', 'distance_km', 'time_min']]
    
    # Save
    os.makedirs('data/standardized', exist_ok=True)
    demand_final.to_csv('data/standardized/Do_demand_table.csv', index=False)
    candidate_final.to_csv('data/standardized/Cj_candidate_table.csv', index=False)
    od_final.to_csv('data/standardized/Dij_od_table.csv', index=False)
    
    print("Standardization complete. Files saved to data/standardized/")
    print(f"Demand Table: {len(demand_final)} rows")
    print(f"Candidate Table: {len(candidate_final)} rows")
    print(f"OD Table: {len(od_final)} rows")

if __name__ == "__main__":
    standardize_data()
