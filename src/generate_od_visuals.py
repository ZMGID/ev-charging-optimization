
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.5)
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS'] # For Chinese support on Mac
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = "/Users/zmair/Library/Mobile Documents/iCloud~md~obsidian/Documents/obsidian CK/论文/面向“碳中和”的电动汽车充电站选址-定容优化模型研究/论文草稿/model/LWBX/images"
DATA_DIR = "/Users/zmair/Library/Mobile Documents/iCloud~md~obsidian/Documents/obsidian CK/论文/面向“碳中和”的电动汽车充电站选址-定容优化模型研究/论文草稿/model/data/processed"

def generate_od_stats_chart():
    df = pd.read_csv(os.path.join(DATA_DIR, "od_matrix.csv"))
    
    # Create a figure with 2 subplots (Distance Dist and Duration Dist)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Distance Distribution
    # Convert meters to km
    distances_km = df['Distance'] / 1000.0
    sns.histplot(distances_km, bins=30, kde=True, color='skyblue', ax=axes[0], alpha=0.7)
    axes[0].set_title('OD 路径行驶距离分布 (Origin-Destination)', fontsize=14)
    axes[0].set_xlabel('行驶距离 (km)', fontsize=12)
    axes[0].set_ylabel('频次', fontsize=12)
    
    # Add mean line
    mean_dist = distances_km.mean()
    axes[0].axvline(mean_dist, color='red', linestyle='--', linewidth=1.5, label=f'平均距离: {mean_dist:.2f}km')
    axes[0].legend()

    # 2. Duration Distribution
    # Convert seconds to minutes
    duration_min = df['Duration'] / 60.0
    sns.histplot(duration_min, bins=30, kde=True, color='lightgreen', ax=axes[1], alpha=0.7)
    axes[1].set_title('OD 路径预计耗时分布 (Origin-Destination)', fontsize=14)
    axes[1].set_xlabel('预计耗时 (分钟)', fontsize=12)
    axes[1].set_ylabel('频次', fontsize=12)
    
    # Add mean line
    mean_time = duration_min.mean()
    axes[1].axvline(mean_time, color='red', linestyle='--', linewidth=1.5, label=f'平均耗时: {mean_time:.1f}min')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "od_stats.png"), dpi=300)
    print("Generated od_stats.png")

if __name__ == "__main__":
    generate_od_stats_chart()
