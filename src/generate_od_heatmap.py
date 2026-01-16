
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

def generate_od_heatmap():
    od_df = pd.read_csv(os.path.join(DATA_DIR, "od_matrix.csv"))
    
    # Pivot the data to create a matrix format (Demand x Candidate -> Distance)
    # The OD matrix is sparse because of the 5km filter. We fill missing with NaN for heatmap clarity.
    pivot_df = od_df.pivot(index='Demand_ID', columns='Candidate_ID', values='Distance')
    
    # Convert to km
    pivot_df = pivot_df / 1000.0

    plt.figure(figsize=(12, 10))
    
    # Use a diverging colormap or sequential with white for NaNs (using mask)
    # Using 'YlOrRd' (Yellow-Orange-Red) where Red is far, Yellow is close.
    # We want close to be 'good' (maybe green?) but usually heatmaps use standard scales.
    # Let's use 'viridis_r' (reversed) so brighter/yellow is closer (0km) and dark is far.
    # Or 'RdYlGn_r' : Red (Far), Green (Close).
    
    sns.heatmap(pivot_df, cmap='RdYlGn_r', center=None,
                cbar_kws={'label': '行驶距离 (km)'},
                xticklabels=False, yticklabels=False) # Too many labels to show clearly

    plt.title('OD 矩阵距离热力图 (需求点 vs 候选点)', fontsize=16)
    plt.xlabel(f'候选站点 (共{pivot_df.shape[1]}个)', fontsize=14)
    plt.ylabel(f'需求点 (共{pivot_df.shape[0]}个)', fontsize=14)
    
    # Add text annotation explainer
    plt.text(pivot_df.shape[1]+2, pivot_df.shape[0], 
             "注: 灰色/白色区域表示\n超出5km服务半径\n不可达", 
             fontsize=10, verticalalignment='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "od_matrix_heatmap.png"), dpi=300)
    print("Generated od_matrix_heatmap.png")

if __name__ == "__main__":
    generate_od_heatmap()
