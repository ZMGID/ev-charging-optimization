"""
地理围栏 (geofence) — 把"显然不能建充电站"的点位过滤掉。

两层过滤:
  1) 名称黑名单:剔除名字含 江/河/桥/水库/湖/码头/渡口 等的 POI;
  2) OSM 水域 polygon:从 OSM 拉一次 natural=water / waterway 的 polygon,
     落在水里的点被剔除。结果缓存到 data/geofence/water.geojson,
     重复运行不再走外网。

公共 API: filter_out_water(df, lon_col='lon', lat_col='lat') -> filtered_df
"""
import os
import re
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

CACHE_DIR = 'data/geofence'
CACHE_FILE = os.path.join(CACHE_DIR, 'water.geojson')

# 一层:名称黑名单 (中文常见水域关键词,避开"江南/河西/水韵"这种地名)
# 优先策略:精确匹配水体后缀 + 必含动词
NAME_BLACKLIST_RE = re.compile(
    r'(?:桥(?!路|街|村)|码头|渡口|水库|湖(?!南|北|滨)|船坞|水闸|游船|江(?:面|心|畔|滩|桥)|河(?:面|心|畔|滩|桥|床))'
)


def _build_bbox():
    import math
    lon0, lat0 = map(float, config.CENTER_LOCATION.split(','))
    half = config.STUDY_AREA_SIDE_KM / 2.0
    deg_lat = half / 111.0
    deg_lon = half / (111.0 * math.cos(math.radians(lat0)))
    # left, bottom, right, top
    return (lon0 - deg_lon, lat0 - deg_lat, lon0 + deg_lon, lat0 + deg_lat)


def _fetch_water_polygon():
    """从 OSM 拉研究区水域 polygon,缓存到本地。"""
    import osmnx as ox
    from shapely.ops import unary_union

    os.makedirs(CACHE_DIR, exist_ok=True)
    left, bottom, right, top = _build_bbox()
    # osmnx 2.x 接口:features_from_bbox(bbox=(left,bottom,right,top), tags=...)
    print(f"  [geofence] 调用 OSM Overpass 拉水域...bbox=({left:.4f},{bottom:.4f},{right:.4f},{top:.4f})")
    tags = {'natural': 'water', 'waterway': True, 'water': True}
    bbox = (left, bottom, right, top)
    gdf = ox.features_from_bbox(bbox=bbox, tags=tags)
    print(f"  [geofence] 拉到 {len(gdf)} 个水域要素")

    # 只保留 polygon/multipolygon,合并为单一几何
    geoms = [g for g in gdf.geometry if g.geom_type in ('Polygon', 'MultiPolygon')]
    if not geoms:
        return None
    union = unary_union(geoms)
    # 缓存到 geojson
    import geopandas as gpd
    out = gpd.GeoDataFrame(geometry=[union], crs='EPSG:4326')
    out.to_file(CACHE_FILE, driver='GeoJSON')
    print(f"  [geofence] 已缓存到 {CACHE_FILE}")
    return union


def _load_water_polygon():
    """优先读缓存,缓存没有则拉一次。"""
    if os.path.exists(CACHE_FILE):
        import geopandas as gpd
        gdf = gpd.read_file(CACHE_FILE)
        if len(gdf):
            return gdf.geometry.iloc[0]
    try:
        return _fetch_water_polygon()
    except Exception as e:
        print(f"  [geofence] OSM 拉取失败:{e};将仅依赖名称黑名单。")
        return None


def filter_by_name(df, name_col='name'):
    if name_col not in df.columns:
        return df, 0
    mask = df[name_col].astype(str).str.contains(NAME_BLACKLIST_RE, na=False, regex=True)
    rejected = int(mask.sum())
    return df[~mask].copy(), rejected


def filter_by_water_polygon(df, lon_col='lon', lat_col='lat', water_poly=None):
    if water_poly is None:
        return df, 0
    from shapely.geometry import Point
    # vectorized 判断 (shapely 2.x 支持 .contains 列表)
    pts = [Point(lon, lat) for lon, lat in zip(df[lon_col], df[lat_col])]
    in_water = [water_poly.contains(p) for p in pts]
    n_in_water = sum(in_water)
    mask = pd.Series(in_water, index=df.index)
    return df[~mask].copy(), n_in_water


def apply_geofence(df, name_col='name', lon_col='lon', lat_col='lat', label=''):
    """双层过滤入口。返回 (df_kept, stats_dict)。"""
    n0 = len(df)
    df1, n_name = filter_by_name(df, name_col=name_col)
    water = _load_water_polygon()
    df2, n_water = filter_by_water_polygon(df1, lon_col=lon_col, lat_col=lat_col, water_poly=water)
    stats = {'label': label, 'before': n0, 'rejected_name': n_name,
             'rejected_water': n_water, 'after': len(df2)}
    print(f"  [geofence:{label}] {n0} -> {len(df2)} (名称黑名单剔除 {n_name},水域剔除 {n_water})")
    return df2, stats


if __name__ == "__main__":
    # 自检:拉一次水域并打印面积
    water = _load_water_polygon()
    if water is not None:
        # 用近似 1° 经度 ≈ 85 km 做面积估算 (粗略)
        from shapely.ops import transform
        import pyproj
        project = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:32651', always_xy=True).transform
        water_m = transform(project, water)
        print(f"水域投影面积约 {water_m.area / 1e6:.2f} km²")
