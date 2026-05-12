import requests
import pandas as pd
import sys
import os
import math
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import config


def fetch_pois(center, radius, keywords, types=None, max_pages=50):
    """Fetch POIs from Amap around API for a single center+radius."""
    url = f"{config.AMAP_HOST}/place/around"
    all_pois = []

    page = 1
    while page <= max_pages:
        params = {
            'key': config.AMAP_KEY,
            'location': center,
            'radius': radius,
            'keywords': keywords,
            'types': types,
            'offset': 20,
            'page': page,
            'extensions': 'base',
        }
        try:
            res = requests.get(url, params=params, timeout=10)
            res.raise_for_status()
            data = res.json()

            if data.get('status') == '1':
                pois = data.get('pois') or []
                if not pois:
                    break
                for p in pois:
                    loc = p['location'].split(',')
                    all_pois.append({
                        'id': p['id'],
                        'name': p['name'],
                        'type': p['type'],
                        'typecode': p['typecode'],
                        'address': p.get('address', ''),
                        'lon': float(loc[0]),
                        'lat': float(loc[1]),
                    })
                page += 1
                time.sleep(0.3)
            else:
                print(f"  API Error: {data.get('info')} (infocode={data.get('infocode')})")
                break
        except Exception as e:
            print(f"  Network error: {e}")
            break
    return all_pois


def build_grid_centers(center_lonlat, side_km, divisions):
    """切分 side_km × side_km 正方形为 divisions × divisions 子格,返回每个子格中心的 (lon, lat)。"""
    lon0, lat0 = center_lonlat
    half_side_km = side_km / 2.0
    cell_km = side_km / divisions
    # 1° lat ≈ 111 km; 1° lon ≈ 111·cos(lat) km
    deg_per_km_lat = 1.0 / 111.0
    deg_per_km_lon = 1.0 / (111.0 * math.cos(math.radians(lat0)))

    centers = []
    for i in range(divisions):
        for j in range(divisions):
            # 子格中心相对偏移(单位:km),从 -half_side+cell/2 到 +half_side-cell/2
            offset_x_km = -half_side_km + cell_km * (j + 0.5)
            offset_y_km = -half_side_km + cell_km * (i + 0.5)
            lon = lon0 + offset_x_km * deg_per_km_lon
            lat = lat0 + offset_y_km * deg_per_km_lat
            centers.append((lon, lat))
    return centers


def grid_fetch(keywords, types, label):
    """按网格扫一遍 + 去重。"""
    center_lon, center_lat = map(float, config.CENTER_LOCATION.split(','))
    grid = build_grid_centers((center_lon, center_lat), config.STUDY_AREA_SIDE_KM, config.GRID_DIVISIONS)
    print(f"\n--- 网格化采集 [{label}] ---")
    print(f"  研究区: 中心 ({center_lon:.4f}, {center_lat:.4f}), 边长 {config.STUDY_AREA_SIDE_KM} km")
    print(f"  网格划分: {config.GRID_DIVISIONS}×{config.GRID_DIVISIONS} = {len(grid)} 个子格, 单格半径 {config.GRID_CELL_RADIUS} m")

    pooled = []
    for idx, (lon, lat) in enumerate(grid):
        center_str = f"{lon:.6f},{lat:.6f}"
        print(f"  [{idx+1}/{len(grid)}] cell @ {center_str}")
        cell_pois = fetch_pois(center_str, config.GRID_CELL_RADIUS, keywords, types=types)
        print(f"    -> 拉到 {len(cell_pois)} 条")
        pooled.extend(cell_pois)

    if not pooled:
        return pd.DataFrame()
    df = pd.DataFrame(pooled)
    before = len(df)
    df.drop_duplicates(subset=['id'], inplace=True)
    print(f"  合并后总计 {before} 条,去重后 {len(df)} 条")

    # 进一步按"研究区正方形"裁剪——网格内圈采集会有少量超出边界的 POI
    half_side_km = config.STUDY_AREA_SIDE_KM / 2.0
    deg_lat = half_side_km / 111.0
    deg_lon = half_side_km / (111.0 * math.cos(math.radians(center_lat)))
    bbox = (center_lon - deg_lon, center_lon + deg_lon,
            center_lat - deg_lat, center_lat + deg_lat)
    df = df[(df['lon'].between(bbox[0], bbox[1])) & (df['lat'].between(bbox[2], bbox[3]))].copy()
    print(f"  裁剪到研究区正方形后剩 {len(df)} 条")
    return df


def main():
    os.makedirs('data/raw', exist_ok=True)

    df_demand = grid_fetch(config.DEMAND_KEYWORDS, config.DEMAND_TYPES, '需求点')
    if not df_demand.empty:
        df_demand['category'] = 'demand'
        df_demand.to_csv('data/raw/demand_pois.csv', index=False)
        print(f"Saved {len(df_demand)} demand POIs -> data/raw/demand_pois.csv")
    else:
        print("Warning: No demand POIs found!")

    df_candidate = grid_fetch(config.CANDIDATE_KEYWORDS, config.CANDIDATE_TYPES, '候选点')
    if not df_candidate.empty:
        df_candidate['category'] = 'candidate'
        df_candidate.to_csv('data/raw/candidate_pois.csv', index=False)
        print(f"Saved {len(df_candidate)} candidate POIs -> data/raw/candidate_pois.csv")
    else:
        print("Warning: No candidate POIs found!")


if __name__ == "__main__":
    main()
