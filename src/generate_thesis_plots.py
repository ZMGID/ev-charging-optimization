"""
重新生成论文图。所有图直接输出到 LWBX/images/ 并按 image{i}.png 命名,
与论文里的 <img src="./images/imageX.png"> 引用对齐。

可生成的图(其它如 image1/image3/image8 是概念框图,需另行处理):
  image2: OD 路径行驶距离 + 耗时分布直方图          (§3.1.2 图 3-1)
  image4: K-Means 需求聚合 + Voronoi 服务分区        (§3.2.1 图 3-3)
  image5: 候选站址空间抽稀(500 m 阈值)             (§3.2.2 图 3-4)
  image6: 基于实际路况耗时的区域充电可达性热力图    (§3.2.3 图 3-5)
  image7: 吉林市新能源汽车保有量预测                (§3.3.1 图 3-6)
"""
import os
import sys
import io
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.spatial import Voronoi, voronoi_plot_2d
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
import requests
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

DATA_RAW_DIR = 'data/raw'
DATA_PROC_DIR = 'data/processed'
IMG_OUTPUT_DIR = 'LWBX/images'
os.makedirs(IMG_OUTPUT_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-paper')
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang HK', 'Heiti TC', 'Songti SC', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 200


# 研究区边界(从 config 派生)
def get_study_bbox():
    lon0, lat0 = map(float, config.CENTER_LOCATION.split(','))
    half = config.STUDY_AREA_SIDE_KM / 2.0
    deg_lat = half / 111.0
    deg_lon = half / (111.0 * math.cos(math.radians(lat0)))
    return (lon0 - deg_lon, lon0 + deg_lon, lat0 - deg_lat, lat0 + deg_lat)


def fetch_static_map(lon_min, lat_min, lon_max, lat_max, zoom=12):
    lon_center = (lon_min + lon_max) / 2
    lat_center = (lat_min + lat_max) / 2
    url = "https://restapi.amap.com/v3/staticmap"
    params = {
        'location': f"{lon_center},{lat_center}",
        'zoom': zoom,
        'size': "1024*1024",
        'scale': 2,
        'key': config.AMAP_KEY,
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        if r.status_code == 200:
            return Image.open(io.BytesIO(r.content))
    except Exception as e:
        print(f"  Map fetch error: {e}")
    return None


# ---------- image2: OD 距离/耗时直方图 ----------
def plot_od_histogram():
    print("[image2] OD 距离与耗时分布...")
    df = pd.read_csv(os.path.join(DATA_PROC_DIR, 'od_matrix.csv'))
    df = df[df['Distance'] < 999000].copy()
    df['dist_km'] = df['Distance'] / 1000.0
    df['dur_min'] = df['Duration'] / 60.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.hist(df['dist_km'], bins=40, color='#3498db', edgecolor='white', alpha=0.85)
    mean_d = df['dist_km'].mean()
    ax.axvline(mean_d, color='#e74c3c', linestyle='--', linewidth=1.5,
               label=f'平均 {mean_d:.2f} km')
    ax.set_xlabel('行驶距离 (km)', fontsize=11)
    ax.set_ylabel('OD 对数量', fontsize=11)
    ax.set_title(f'(a) 行驶距离分布(N = {len(df):,})', fontsize=12)
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.4)

    ax = axes[1]
    ax.hist(df['dur_min'], bins=40, color='#27ae60', edgecolor='white', alpha=0.85)
    mean_t = df['dur_min'].mean()
    ax.axvline(mean_t, color='#e74c3c', linestyle='--', linewidth=1.5,
               label=f'平均 {mean_t:.1f} 分钟')
    ax.set_xlabel('预计耗时 (分钟)', fontsize=11)
    ax.set_ylabel('OD 对数量', fontsize=11)
    ax.set_title('(b) 预计耗时分布', fontsize=12)
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.4)

    plt.tight_layout()
    out = os.path.join(IMG_OUTPUT_DIR, 'image2.png')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"  saved {out}")


# ---------- image4: K-Means + Voronoi ----------
def plot_kmeans_voronoi():
    print("[image4] K-Means + Voronoi...")
    df_raw = pd.read_csv(os.path.join(DATA_RAW_DIR, 'demand_pois.csv'))
    df_c = pd.read_csv(os.path.join(DATA_PROC_DIR, 'demand_points.csv'))

    points = df_c[['lon', 'lat']].values
    vor = Voronoi(points)

    fig, ax = plt.subplots(figsize=(10, 8))
    voronoi_plot_2d(vor, ax=ax, show_vertices=False, line_colors='#bdc3c7',
                    line_width=1.2, line_alpha=0.6, point_size=0)

    ax.scatter(df_raw['lon'], df_raw['lat'], s=4, c='#95a5a6', alpha=0.35,
               label=f'原始需求 POI (n={len(df_raw)})')

    w_min, w_max = df_c['weight'].min(), df_c['weight'].max()
    sizes = 30 + (df_c['weight'] - w_min) / max(w_max - w_min, 1) * 200
    ax.scatter(df_c['lon'], df_c['lat'], s=sizes, c='#e74c3c',
               edgecolors='white', linewidth=0.8,
               label=f'聚合质心 (K={len(df_c)})', zorder=10)

    ax.set_title('K-Means 需求聚合与 Voronoi 服务分区(20×20 km 研究区)', fontsize=13, pad=12)
    ax.set_xlabel('经度')
    ax.set_ylabel('纬度')
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle='--', alpha=0.3)

    lon_min, lon_max, lat_min, lat_max = get_study_bbox()
    pad = 0.005
    ax.set_xlim(lon_min - pad, lon_max + pad)
    ax.set_ylim(lat_min - pad, lat_max + pad)

    plt.tight_layout()
    out = os.path.join(IMG_OUTPUT_DIR, 'image4.png')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"  saved {out}")


# ---------- image5: 候选抽稀 ----------
def plot_spatial_thinning():
    print("[image5] 候选站址空间抽稀...")
    df_raw = pd.read_csv(os.path.join(DATA_RAW_DIR, 'candidate_pois.csv'))
    df_p = pd.read_csv(os.path.join(DATA_PROC_DIR, 'candidate_sites.csv'))

    # 把"被剔除"的精确标出来:raw 减去 processed
    kept_ids = set(df_p['name'])  # processed 保留了 name
    df_rej = df_raw[~df_raw['name'].isin(kept_ids)]

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(df_rej['lon'], df_rej['lat'], s=14, c='#b0bec5', marker='x',
               alpha=0.55, label=f'剔除点 (n={len(df_rej)})')
    ax.scatter(df_p['lon'], df_p['lat'], s=60, c='#2ecc71', marker='*',
               edgecolors='black', linewidth=0.5,
               label=f'保留候选 (n={len(df_p)})', zorder=10)

    # 500 m 约束圈(只画少量,免得图太花)
    radius_deg = 0.005  # ~500 m
    # 抽样画 30 个圈即可
    sample = df_p.sample(min(30, len(df_p)), random_state=42)
    for _, row in sample.iterrows():
        circle = mpatches.Circle((row['lon'], row['lat']), radius_deg,
                                  color='#2ecc71', alpha=0.06, fill=True)
        ax.add_patch(circle)
        circle_edge = mpatches.Circle((row['lon'], row['lat']), radius_deg,
                                       color='#2ecc71', alpha=0.25, fill=False,
                                       linestyle='--')
        ax.add_patch(circle_edge)

    ax.set_title('候选站址空间抽稀(500 m 互斥半径,抽样圈示意)', fontsize=13, pad=12)
    ax.set_xlabel('经度')
    ax.set_ylabel('纬度')
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle=':', alpha=0.5)

    lon_min, lon_max, lat_min, lat_max = get_study_bbox()
    pad = 0.005
    ax.set_xlim(lon_min - pad, lon_max + pad)
    ax.set_ylim(lat_min - pad, lat_max + pad)

    plt.tight_layout()
    out = os.path.join(IMG_OUTPUT_DIR, 'image5.png')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"  saved {out}")


# ---------- image6: 可达性热力图 ----------
def plot_od_heatmap():
    print("[image6] 区域充电可达性热力图...")
    df_dem = pd.read_csv(os.path.join(DATA_PROC_DIR, 'demand_points.csv'))
    df_od = pd.read_csv(os.path.join(DATA_PROC_DIR, 'od_matrix.csv'))
    df_can = pd.read_csv(os.path.join(DATA_PROC_DIR, 'candidate_sites.csv'))

    # 各需求点到最近候选的耗时(分钟)
    df_acc = df_od[df_od['Duration'] < 999000].groupby('Demand_ID')['Duration'].min().reset_index()
    df_acc['min_time_min'] = df_acc['Duration'] / 60.0
    df = pd.merge(df_dem, df_acc, left_on='id', right_on='Demand_ID', how='left')
    df['min_time_min'] = df['min_time_min'].fillna(20.0)

    lon_min, lon_max, lat_min, lat_max = get_study_bbox()

    x = df['lon'].values
    y = df['lat'].values
    z = df['min_time_min'].values

    grid_x, grid_y = np.mgrid[lon_min:lon_max:300j, lat_min:lat_max:300j]
    grid_z = griddata((x, y), z, (grid_x, grid_y), method='cubic')

    # mask: 距离最近需求点 > ~3.3 km(0.030 deg)的区域置 NaN
    tree = cKDTree(np.column_stack([x, y]))
    dists, _ = tree.query(np.column_stack([grid_x.ravel(), grid_y.ravel()]))
    dists = dists.reshape(grid_x.shape)
    grid_z[dists > 0.030] = np.nan

    fig, ax = plt.subplots(figsize=(11, 11))
    ax.set_box_aspect(1)

    basemap = fetch_static_map(lon_min, lat_min, lon_max, lat_max, zoom=12)
    if basemap is not None:
        ax.imshow(basemap, extent=[lon_min, lon_max, lat_min, lat_max],
                  aspect='auto', alpha=0.9)

    levels = np.linspace(0, 15, 31)
    cf = ax.contourf(grid_x, grid_y, grid_z, levels=levels, cmap='RdYlGn_r',
                     alpha=0.55, extend='both')
    cs = ax.contour(grid_x, grid_y, grid_z, levels=[3, 6, 9, 12],
                    colors='black', linewidths=0.7, alpha=0.35)
    plt.clabel(cs, inline=1, fontsize=9, fmt='%d min')

    cbar = fig.colorbar(cf, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label('最近候选站耗时 (分钟)', fontsize=12)

    ax.scatter(df_dem['lon'], df_dem['lat'], c='#2c3e50', s=28,
               edgecolors='white', linewidth=0.6, alpha=0.85,
               label=f'需求聚类点 (N={len(df_dem)})', zorder=5)
    ax.scatter(df_can['lon'], df_can['lat'], c='#f1c40f', s=80, marker='*',
               edgecolors='black', linewidth=0.6,
               label=f'候选站址 (M={len(df_can)})', zorder=6)

    ax.set_xlabel('经度', fontsize=12)
    ax.set_ylabel('纬度', fontsize=12)
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)

    plt.tight_layout()
    out = os.path.join(IMG_OUTPUT_DIR, 'image6.png')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"  saved {out}")


# ---------- image7: EV 保有量预测 ----------
def plot_ev_forecast():
    print("[image7] EV 保有量预测...")
    years = np.arange(2024, 2031)
    base_2024 = 2.26  # 万辆
    # 三种 CAGR 情景
    scenarios = {
        '保守 (CAGR 25%)': 0.25,
        '基准 (CAGR 35%)': 0.35,
        '乐观 (CAGR 45%)': 0.45,
    }
    colors = {'保守 (CAGR 25%)': '#3498db', '基准 (CAGR 35%)': '#e67e22', '乐观 (CAGR 45%)': '#27ae60'}

    fig, ax = plt.subplots(figsize=(9, 5))

    for label, g in scenarios.items():
        vals = base_2024 * (1 + g) ** (years - 2024)
        ls = '-' if '基准' in label else '--'
        lw = 2.4 if '基准' in label else 1.6
        ax.plot(years, vals, ls, color=colors[label], linewidth=lw, marker='o',
                markersize=5, label=label)
        # 末端标 2030 年的数
        ax.annotate(f'{vals[-1]:.1f} 万辆', xy=(years[-1], vals[-1]),
                    xytext=(5, 0), textcoords='offset points',
                    fontsize=9, color=colors[label],
                    fontweight='bold' if '基准' in label else 'normal')

    ax.axhline(base_2024, color='#7f8c8d', linestyle=':', linewidth=1, alpha=0.7)
    ax.text(2026.5, base_2024 - 0.7, f'2024 基准: {base_2024} 万辆',
            fontsize=10, color='#7f8c8d', style='italic')

    ax.set_xlabel('年份', fontsize=12)
    ax.set_ylabel('EV 保有量 (万辆)', fontsize=12)
    ax.set_title('吉林市新能源汽车保有量预测(2024–2030)', fontsize=13, pad=10)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle=':', alpha=0.4)
    ax.set_xticks(years)

    plt.tight_layout()
    out = os.path.join(IMG_OUTPUT_DIR, 'image7.png')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"  saved {out}")


if __name__ == "__main__":
    plot_od_histogram()
    plot_kmeans_voronoi()
    plot_spatial_thinning()
    plot_od_heatmap()
    plot_ev_forecast()
    print("\nAll thesis plots regenerated -> LWBX/images/")
