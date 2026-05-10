import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.spatial import Voronoi, voronoi_plot_2d
import seaborn as sns
import os
import sys
import requests
from PIL import Image
from io import BytesIO

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import config
except ImportError:
    class Config:
        AMAP_KEY = "0f284c2ac389ac374716f0dc82385f85" 
    config = Config()

def fetch_static_map(lon_min, lat_min, lon_max, lat_max, zoom=13):
    """
    Fetch a static map from Amap API that roughly covers the bounding box.
    """
    lon_center = (lon_min + lon_max) / 2
    lat_center = (lat_min + lat_max) / 2
    
    url = "https://restapi.amap.com/v3/staticmap"
    params = {
        'location': f"{lon_center},{lat_center}",
        'zoom': zoom,
        'size': "1024*1024",
        'scale': 2,
        'key': config.AMAP_KEY
    }
    
    print(f"Fetching base map from Amap (Center: {lon_center:.4f}, {lat_center:.4f}, Zoom: {zoom})...")
    try:
        response = requests.get(url, params=params, timeout=10)
        if response.status_code == 200:
            return Image.open(BytesIO(response.content))
        else:
            print(f"Failed to fetch map: {response.status_code}")
            return None
    except Exception as e:
        print(f"Map fetch error: {e}")
        return None

# Configuration
DATA_RAW_DIR = 'data/raw'
DATA_PROC_DIR = 'data/processed'
IMG_OUTPUT_DIR = 'images'
os.makedirs(IMG_OUTPUT_DIR, exist_ok=True)

# Set Style - using a built-in style that approximates academic quality
plt.style.use('seaborn-v0_8-paper')
# Customizing for Chinese font support
# MacOS usually has 'Arial Unicode MS', 'PingFang HK', 'Heiti TC'. 
# We prioritize these for the user's Mac environment.
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang HK', 'Heiti TC', 'Songti SC', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

def plot_kmeans_voronoi():
    print("Generating Figure 3-2: K-Means Voronoi...")
    
    # Load Data
    try:
        df_raw = pd.read_csv(os.path.join(DATA_RAW_DIR, 'demand_pois.csv'))
        df_centroids = pd.read_csv(os.path.join(DATA_PROC_DIR, 'demand_points.csv'))
    except FileNotFoundError:
        print("Data not found for Voronoi plot.")
        return

    # Prepare Voronoi
    points = df_centroids[['lon', 'lat']].values
    vor = Voronoi(points)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 1. Plot Voronoi regions
    voronoi_plot_2d(vor, ax=ax, show_vertices=False, line_colors='#bdc3c7', line_width=1.5, line_alpha=0.6, point_size=0)

    # 2. Plot Raw Points (faint)
    # We don't have cluster labels in raw file easily unless we re-run kmeans or merge.
    # Just plot them all gray for "density" context.
    ax.scatter(df_raw['lon'], df_raw['lat'], s=5, c='#95a5a6', alpha=0.3, label='原始需求点 (Raw POIs)')

    # 3. Plot Centroids (sized by weight)
    # Normalize weight for size
    w_min, w_max = df_centroids['weight'].min(), df_centroids['weight'].max()
    sizes = 50 + (df_centroids['weight'] - w_min) / (w_max - w_min) * 200
    
    sc = ax.scatter(df_centroids['lon'], df_centroids['lat'], s=sizes, c='#e74c3c', edgecolors='white', linewidth=1, label='聚合质心 (Centroids)', zorder=10)

    # Styling
    ax.set_title("需求聚合覆盖与 Voronoi 服务分区", fontsize=14, pad=15)
    ax.set_xlabel("经度")
    ax.set_ylabel("纬度")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Crop to data bounds (Voronoi is infinite)
    pad = 0.02
    ax.set_xlim(df_raw['lon'].min() - pad, df_raw['lon'].max() + pad)
    ax.set_ylim(df_raw['lat'].min() - pad, df_raw['lat'].max() + pad)

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_OUTPUT_DIR, 'demand_voronoi.png'))
    plt.close()
    print("Saved demand_voronoi.png")


def plot_spatial_thinning():
    print("Generating Figure 3-X: Spatial Thinning...")
    
    try:
        df_raw = pd.read_csv(os.path.join(DATA_RAW_DIR, 'candidate_pois.csv'))
        df_proc = pd.read_csv(os.path.join(DATA_PROC_DIR, 'candidate_sites.csv'))
    except FileNotFoundError:
        print("Data not found for Thinning plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 8))

    # 1. Plot ALL raw candidates (Rejected ones effectively)
    # Filter out the kept ones to show "Rejected" explicitly? 
    # Or just plot Raw as base, then Proc on top.
    ax.scatter(df_raw['lon'], df_raw['lat'], s=20, c='#b0bec5', marker='x', alpha=0.5, label='剔除点 (Rejected)')

    # 2. Plot Processed Candidates
    ax.scatter(df_proc['lon'], df_proc['lat'], s=60, c='#2ecc71', marker='*', edgecolors='black', linewidth=0.5, label='候选站址 (Accepted)', zorder=10)

    # 3. Draw 200m constraint circles
    # 200m approx 0.002 degrees
    radius = 0.002
    for _, row in df_proc.iterrows():
        circle = mpatches.Circle((row['lon'], row['lat']), radius, color='#2ecc71', alpha=0.1, fill=True)
        ax.add_patch(circle)
        # Boundary
        circle_edge = mpatches.Circle((row['lon'], row['lat']), radius, color='#2ecc71', alpha=0.3, fill=False, linestyle='--')
        ax.add_patch(circle_edge)

    # Styling
    ax.set_title("候选站址空间抽稀 (200米约束)", fontsize=14, pad=15)
    ax.set_xlabel("经度")
    ax.set_ylabel("纬度")
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_OUTPUT_DIR, 'candidate_thinning.png'))
    plt.close()
    print("Saved candidate_thinning.png")


from scipy.interpolate import griddata

def plot_od_heatmap():
    print("Generating Figure 3-4: Premium Accessibility Heatmap...")
    
    try:
        df_dem = pd.read_csv(os.path.join(DATA_PROC_DIR, 'demand_points.csv'))
        df_od = pd.read_csv(os.path.join(DATA_PROC_DIR, 'od_matrix.csv'))
        df_can = pd.read_csv(os.path.join(DATA_PROC_DIR, 'candidate_sites.csv'))
    except FileNotFoundError:
        print("Data not found for Heatmap.")
        return

    # 1. Calculate Metric
    df_access = df_od.groupby('Demand_ID')['Duration'].min().reset_index()
    df_access['min_time_min'] = df_access['Duration'] / 60.0
    df_merged = pd.merge(df_dem, df_access, left_on='id', right_on='Demand_ID', how='left')
    max_val = df_merged['min_time_min'].max()
    df_merged['min_time_min'] = df_merged['min_time_min'].fillna(15.0) # Assume 15m for unreachables

    # 2. Setup Precise Bounds (as requested)
    lon_min, lon_max = 126.525, 126.58
    lat_min, lat_max = 43.82, 43.855

    # 3. Interpolate (High resolution for smooth look)
    x = df_merged['lon'].values
    y = df_merged['lat'].values
    z = df_merged['min_time_min'].values

    # Use 500j for ultra-smooth contours
    grid_x, grid_y = np.mgrid[lon_min:lon_max:500j, lat_min:lat_max:500j]
    grid_z = griddata((x, y), z, (grid_x, grid_y), method='cubic')

    # Create a "Rounded" Boundary Mask
    # We only show the heatmap within a certain distance of actual demand points
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([x, y]))
    # Query distances for all points in the grid
    dists, _ = tree.query(np.column_stack([grid_x.ravel(), grid_y.ravel()]))
    dists = dists.reshape(grid_x.shape)
    
    # Threshold: ~0.008 degrees (~800 meters) creates a nice rounded "envelope"
    mask = dists > 0.008
    grid_z[mask] = np.nan

    # Figure Setup: Square figure
    fig, ax = plt.subplots(figsize=(25, 25))
    
    # Force the plotting area (axes) to be a perfect square
    ax.set_box_aspect(1)

    # 4. Basemap
    basemap = fetch_static_map(lon_min, lat_min, lon_max, lat_max, zoom=14)
    if basemap:
        center_lon = (lon_min + lon_max) / 2
        center_lat = (lat_min + lat_max) / 2
        span_lon = 360 / (2**14) * 4
        span_lat = span_lon * np.cos(np.radians(center_lat))
        extent = [center_lon - span_lon/2, center_lon + span_lon/2,
                  center_lat - span_lat/2, center_lat + span_lat/2]
        ax.imshow(basemap, extent=extent, aspect='auto', alpha=1.0)
    
    # 5. Plot Heatmap (Semi-transparent with refined levels)
    # Range adjusted to 0-12m as requested
    levels = np.linspace(0, 12, 41) # High granularity
    contourf = ax.contourf(grid_x, grid_y, grid_z, levels=levels, cmap='RdYlGn_r', alpha=0.55, extend='both')
    
    # Add subtle contour lines for "organic" feel (3, 6, 9 min)
    contour = ax.contour(grid_x, grid_y, grid_z, levels=[3, 6, 9], colors='black', linewidths=0.8, alpha=0.3)
    plt.clabel(contour, inline=1, fontsize=12, fmt='%1.0f min')
    
    # Colorbar Refinement
    cbar = fig.colorbar(contourf, ax=ax, shrink=0.6, pad=0.03)
    cbar.set_label('最近充电站耗时 (分钟)', fontsize=24, labelpad=20)
    cbar.ax.tick_params(labelsize=20)
    
    # 6. Premium Overlay Points
    # Demand points: Small dots with white border
    ax.scatter(df_dem['lon'], df_dem['lat'], c='#2c3e50', s=120, edgecolors='white', linewidth=1.5, alpha=0.8, label='人口/充电需求聚类点', zorder=5)
    
    # Candidate sites: Large gold stars
    ax.scatter(df_can['lon'], df_can['lat'], c='#f1c40f', s=600, marker='*', edgecolors='black', linewidth=2.0, label='初选候选充电站址', zorder=6)

    # Styling (No title, fits in caption better)
    ax.set_xlabel("经度 (Longitude)", fontsize=22)
    ax.set_ylabel("纬度 (Latitude)", fontsize=22)
    ax.tick_params(axis='both', which='major', labelsize=18)
    
    # Professional legend
    ax.legend(loc='upper right', fontsize=20, frameon=True, shadow=True, borderpad=1)
    
    if basemap:
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_OUTPUT_DIR, 'od_accessibility_heatmap.png'), dpi=150) # 150 DPI for 25x25 is huge
    plt.close()
    print("Saved od_accessibility_heatmap.png")

if __name__ == "__main__":
    plot_kmeans_voronoi()
    plot_spatial_thinning()
    plot_od_heatmap()
