import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config

def perform_clustering():
    print("Loading raw data...")
    try:
        df_demand = pd.read_csv('data/raw/demand_pois.csv')
        df_candidate = pd.read_csv('data/raw/candidate_pois.csv')
    except FileNotFoundError:
        print("Error: Raw data files not found. Run data_collection.py first.")
        return

    print(f"Loaded {len(df_demand)} demand POIs and {len(df_candidate)} candidate POIs.")

    # 0. 地理围栏:剔除水域内 POI 与名称黑名单
    from src.geofence import apply_geofence
    df_demand, _ = apply_geofence(df_demand, label='需求 POI')
    df_candidate, _ = apply_geofence(df_candidate, label='候选 POI')

    # 1. Process Demand Points (K-Means Clustering)
    # We want N_DEMAND_CLUSTERS (e.g., 60)
    # If raw points < N, we just use raw points
    n_clusters = min(config.N_DEMAND_CLUSTERS, len(df_demand))
    
    print(f"Clustering demand points into {n_clusters} clusters...")
    
    coords = df_demand[['lon', 'lat']].values
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df_demand['cluster'] = kmeans.fit_predict(coords)
    
    # Calculate weights (number of POIs per cluster)
    # In a real scenario, we might weight by "type" (e.g. Mall > Residential), 
    # but for now we count 1 POI = 1 weight unit.
    cluster_centers = kmeans.cluster_centers_
    cluster_weights = df_demand.groupby('cluster').size().values
    
    # Create Demand Points DataFrame
    # ID: D_0, D_1, ...
    demand_data = []
    for i in range(n_clusters):
        demand_data.append({
            'id': f'D_{i}',
            'lon': cluster_centers[i][0],
            'lat': cluster_centers[i][1],
            'weight': cluster_weights[i],
            'original_count': cluster_weights[i]
        })
    
    df_demand_processed = pd.DataFrame(demand_data)
    
    # Validate weights sum
    total_raw = len(df_demand)
    total_processed = df_demand_processed['weight'].sum()
    print(f"Demand processing check: Raw {total_raw} == Processed {total_processed}")
    
    # 2. Process Candidate Sites
    # Filter out "Entrances" and "Exits" to reduce noise
    print("Filtering and thinning candidate sites...")
    df_candidate = df_candidate[~df_candidate['name'].str.contains('出入口|出口|入口|收费站')]
    
    # Spatial thinning: 在 20×20 km 范围下,提高阈值到 ~500m 防止候选点过多
    # 0.005 deg ≈ 555 m (纬度), 在吉林市纬度 43.87° 处经度方向 0.005 deg ≈ 401 m
    selected_indices = []
    forbidden_zones = [] # List of (lat, lon)

    def is_far_enough(lat, lon, others, threshold_deg=0.005): # ~500m
        for (olat, olon) in others:
            if abs(lat - olat) < threshold_deg and abs(lon - olon) < threshold_deg:
                return False
        return True
        
    for idx, row in df_candidate.iterrows():
        if is_far_enough(row['lat'], row['lon'], forbidden_zones):
            selected_indices.append(idx)
            forbidden_zones.append((row['lat'], row['lon']))
            
    df_candidate_filtered = df_candidate.loc[selected_indices]
    
    candidate_data = []
    for idx, row in df_candidate_filtered.iterrows():
        candidate_data.append({
            'id': f'C_{idx}', # Re-index
            'lon': row['lon'],
            'lat': row['lat'],
            'type': row['type'],
            'name': row['name']
        })
    df_candidate_processed = pd.DataFrame(candidate_data)
    
    # Save
    os.makedirs('data/processed', exist_ok=True)
    df_demand_processed.to_csv('data/processed/demand_points.csv', index=False)
    df_candidate_processed.to_csv('data/processed/candidate_sites.csv', index=False)
    
    print(f"Saved {len(df_demand_processed)} demand centers to data/processed/demand_points.csv")
    print(f"Saved {len(df_candidate_processed)} candidate sites (filtered from {len(df_candidate)}) to data/processed/candidate_sites.csv")

if __name__ == "__main__":
    perform_clustering()
