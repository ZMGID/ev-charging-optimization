import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.spatial import Voronoi, voronoi_plot_2d
import seaborn as sns
import os
import sys

# Add parent directory to path to import config if needed (though we use raw data mostly)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
    print("Generating Figure 3-3: Accessibility Heatmap...")
    
    try:
        df_dem = pd.read_csv(os.path.join(DATA_PROC_DIR, 'demand_points.csv'))
        df_od = pd.read_csv(os.path.join(DATA_PROC_DIR, 'od_matrix.csv'))
        df_can = pd.read_csv(os.path.join(DATA_PROC_DIR, 'candidate_sites.csv')) # For context
    except FileNotFoundError:
        print("Data not found for Heatmap.")
        return

    # 1. Calculate Metric: Min time to nearest station for each Demand Point
    # Group by Demand_ID, get min Duration
    df_access = df_od.groupby('Demand_ID')['Duration'].min().reset_index()
    df_access['min_time_min'] = df_access['Duration'] / 60.0 # Convert to minutes
    
    # Merge back to get lon/lat
    df_merged = pd.merge(df_dem, df_access, left_on='id', right_on='Demand_ID', how='left')
    
    # Fill NaN (unreachable) with a high value or max observed
    max_val = df_merged['min_time_min'].max()
    df_merged['min_time_min'] = df_merged['min_time_min'].fillna(max_val * 1.2)

    # 2. Interpolate to Grid
    x = df_merged['lon'].values
    y = df_merged['lat'].values
    z = df_merged['min_time_min'].values

    # Creates grid
    grid_x, grid_y = np.mgrid[x.min():x.max():100j, y.min():y.max():100j]
    
    # Interpolate
    grid_z = griddata((x, y), z, (grid_x, grid_y), method='cubic')

    fig, ax = plt.subplots(figsize=(10, 8))

    # 3. Plot Contour/Heatmap
    # Levels: 0-5 min (Great), 5-10 (Good), 10-20 (Fair), >20 (Poor)
    # 3. Plot Contour/Heatmap
    # Levels: Focus on 0-15 for more contrast
    levels = np.linspace(0, 15, 20)
    contour = ax.contourf(grid_x, grid_y, grid_z, levels=levels, cmap='RdYlGn_r', alpha=0.9, extend='both')
    
    # Colorbar
    cbar = fig.colorbar(contour, ax=ax, label='最近充电站到达时间 (分钟)')
    
    # 4. Overlay Points for context
    ax.scatter(df_dem['lon'], df_dem['lat'], c='black', s=30, alpha=0.6, label='需求点')
    ax.scatter(df_can['lon'], df_can['lat'], c='white', edgecolors='black', s=150, marker='*', linewidth=1.5, label='候选站')

    # Styling
    ax.set_title("区域充电可达性热力图 (基于实际路况耗时)", fontsize=14, pad=15)
    ax.set_xlabel("经度")
    ax.set_ylabel("纬度")
    ax.legend(loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_OUTPUT_DIR, 'od_accessibility_heatmap.png'))
    plt.close()
    print("Saved od_accessibility_heatmap.png")

if __name__ == "__main__":
    plot_kmeans_voronoi()
    plot_spatial_thinning()
    plot_od_heatmap()
