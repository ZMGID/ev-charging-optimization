import pandas as pd
import requests
import time
import sys
import os
import numpy as np
import math

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

def calculate_od_matrix():
    print("Loading processed data...")
    try:
        df_demand = pd.read_csv('data/processed/demand_points.csv')
        df_candidate = pd.read_csv('data/processed/candidate_sites.csv')
    except FileNotFoundError:
        print("Error: Processed data files not found. Run clustering.py first.")
        return

    n_demand = len(df_demand)
    n_candidate = len(df_candidate)
    
    # Initialize matrices
    print(f"Initializing OD matrix calculation for {n_demand} x {n_candidate} pairs...")
    
    # We will store results in a long-format CSV
    od_list = []
    
    url = f"{config.AMAP_HOST}/distance"
    count_api_calls = 0
    
    for c_idx, cand in df_candidate.iterrows():
        cand_lat, cand_lon = cand['lat'], cand['lon']
        cand_str = f"{cand_lon},{cand_lat}"
        
        # Filter demands within rough radius
        relevant_demands = []
        for d_idx, dem in df_demand.iterrows():
            dem_lat, dem_lon = dem['lat'], dem['lon']
            dist_km = haversine_km(dem_lat, dem_lon, cand_lat, cand_lon)
            
            if dist_km <= config.SERVICE_RADIUS_KM:
                relevant_demands.append(dem)
            else:
                # Add large penalty
                od_list.append({
                    'Demand_ID': dem['id'],
                    'Candidate_ID': cand['id'],
                    'Distance': 999999,
                    'Duration': 999999
                })
        
        if not relevant_demands:
            continue
            
        # Batch relevant demands
        batch_size = 50 
        
        for i in range(0, len(relevant_demands), batch_size):
            batch = relevant_demands[i:i+batch_size]
            origins_str = "|".join([f"{d['lon']},{d['lat']}" for d in batch])
            
            params = {
                'key': config.AMAP_KEY,
                'origins': origins_str,
                'destination': cand_str,
                'type': 1  # Driving
            }
            
            retry_count = 0
            max_retries = 3
            while retry_count < max_retries:
                try:
                    res = requests.get(url, params=params, timeout=5)
                    data = res.json()
                    
                    if data['status'] == '1' and 'results' in data:
                        results = data['results']
                        for j, result in enumerate(results):
                            dem_row = batch[j]
                            od_list.append({
                                'Demand_ID': dem_row['id'],
                                'Candidate_ID': cand['id'],
                                'Distance': float(result['distance']),  # meters
                                'Duration': float(result['duration'])   # seconds
                            })
                        count_api_calls += 1
                        time.sleep(0.2) # Sleep to respect QPS
                        break # Success
                    elif 'limit' in str(data.get('info', '')).lower() or data['info'] == 'CUQPS_HAS_EXCEEDED_THE_LIMIT':
                        print(f"QPS Limit hit. Sleeping... (Retry {retry_count+1})")
                        time.sleep(2)
                        retry_count += 1
                    else:
                        print(f"API Error for Candidate {cand['id']}: {data.get('info')}")
                        break
                except Exception as e:
                    print(f"Network Error: {e}")
                    time.sleep(1)
                    retry_count += 1
        
        if c_idx % 10 == 0:
             print(f"Processed {c_idx}/{n_candidate} candidates...")

            
    print(f"OD Matrix calculation done. Total API calls: {count_api_calls}")
    
    df_od = pd.DataFrame(od_list)
    df_od.to_csv('data/processed/od_matrix.csv', index=False)
    print("Saved data/processed/od_matrix.csv")

if __name__ == "__main__":
    calculate_od_matrix()
