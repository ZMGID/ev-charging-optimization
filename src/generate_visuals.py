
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
DATA_DIR = "/Users/zmair/Library/Mobile Documents/iCloud~md~obsidian/Documents/obsidian CK/论文/面向“碳中和”的电动汽车充电站选址-定容优化模型研究/论文草稿/model"

def generate_ev_forecast_chart():
    years = np.arange(2025, 2031)
    # Data from text (Unit: Wan units)
    # 2025 start around 2.3-2.6. Let's use 2.45 as start.
    start_val = 2.45
    
    # Scenarios growth rates and targets
    # Conservative: 2030 -> 4.9
    # Baseline: 2030 -> 9.5
    # Optimistic: 2030 -> 16.0
    
    # We can use simple geometric growth or just interpolate. 
    # The text mentions CAGR. 
    # Conservative (20%): 2.45 * (1.2)^t
    cagr_cons = 0.15 # Adjusted to fit endpoint roughly
    # Check: 2.45 * (1.15)^5 = 4.92 (Close enough)
    
    cagr_base = 0.31 # Adjusted
    # Check: 2.45 * (1.31)^5 = 9.45 (Close enough)
    
    cagr_opt = 0.455 # Adjusted
    # Check: 2.45 * (1.455)^5 = 15.98 (Close enough)

    cons_data = [2.45 * (1.148 ** (y - 2025)) for y in years]
    base_data = [2.45 * (1.312 ** (y - 2025)) for y in years]
    opt_data  = [2.45 * (1.456 ** (y - 2025)) for y in years]

    plt.figure(figsize=(10, 6))
    plt.plot(years, cons_data, marker='o', label='保守情景', linestyle='--', color='gray')
    plt.plot(years, base_data, marker='s', label='基准情景', linestyle='-', color='blue')
    plt.plot(years, opt_data,  marker='^', label='乐观情景', linestyle='-.', color='green')
    
    plt.title('吉林市新能源汽车保有量预测 (2025-2030)', fontsize=16)
    plt.ylabel('保有量 (万辆)', fontsize=14)
    plt.xlabel('年份', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    # Add annotations for 2030
    plt.text(2030.1, cons_data[-1], f"{cons_data[-1]:.1f}", va='center')
    plt.text(2030.1, base_data[-1], f"{base_data[-1]:.1f}", va='center')
    plt.text(2030.1, opt_data[-1],  f"{opt_data[-1]:.1f}", va='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ev_forecast.png"), dpi=300)
    print("Generated ev_forecast.png")

def generate_pareto_chart():
    df = pd.read_csv(os.path.join(DATA_DIR, "results/pareto_solutions.csv"))
    
    # Convert Cost to Millions
    df['Cost_Million'] = df['Z1_Cost_RMB'] / 10000
    
    plt.figure(figsize=(10, 6))
    
    # Plot all points
    sns.scatterplot(data=df, x='Cost_Million', y='Z2_Time_Hours', s=100, color='royalblue', edgecolor='w', zorder=2)
    
    # Highlight endpoints and knee
    # Sort by cost
    df_sorted = df.sort_values('Z1_Cost_RMB')
    
    # Min Cost (Last in sorted if optimizing both min, trade-off means min cost has max time)
    # The CSV seems sorted by Z1 ascending? Let's check CSV later. assuming standard trade-off.
    min_cost = df.loc[df['Z1_Cost_RMB'].idxmin()]
    min_time = df.loc[df['Z2_Time_Hours'].idxmin()]
    
    # Knee point (simple distance to origin normalized, or just pick a middle one)
    # Let's verify knee visually or pick a representative.
    # We will annotate Min Cost and Min Time
    
    plt.scatter(min_cost['Cost_Million'], min_cost['Z2_Time_Hours'], color='red', s=150, zorder=3, label='成本优先 (方案B)')
    plt.scatter(min_time['Cost_Million'], min_time['Z2_Time_Hours'], color='green', s=150, zorder=3, label='时间优先 (方案A)')
    
    plt.title('充电站选址-定容多目标优化 Pareto 前沿', fontsize=16)
    plt.xlabel('年化总成本 (万元)', fontsize=14)
    plt.ylabel('系统总耗时 (小时/天)', fontsize=14)
    
    # Annotate
    plt.annotate(f"成本优先\n{min_cost['Cost_Million']:.0f}万, {min_cost['Z2_Time_Hours']:.0f}h", 
                 (min_cost['Cost_Million'], min_cost['Z2_Time_Hours']),
                 xytext=(10, 10), textcoords='offset points')
    
    plt.annotate(f"时间优先\n{min_time['Cost_Million']:.0f}万, {min_time['Z2_Time_Hours']:.0f}h", 
                 (min_time['Cost_Million'], min_time['Z2_Time_Hours']),
                 xytext=(10, 10), textcoords='offset points')

    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "pareto_front.png"), dpi=300)
    print("Generated pareto_front.png")

    # Generate Markdown Table for comparison
    with open(os.path.join(OUTPUT_DIR, "solution_comparison.md"), "w") as f:
        f.write("| 指标 | 时间优先方案 (Solution A) | 成本优先方案 (Solution B) |\n")
        f.write("| :--- | :--- | :--- |\n")
        f.write(f"| 年化总成本 (万元) | {min_time['Cost_Million']:.2f} | {min_cost['Cost_Million']:.2f} |\n")
        f.write(f"| 系统总耗时 (小时) | {min_time['Z2_Time_Hours']:.2f} | {min_cost['Z2_Time_Hours']:.2f} |\n")
        
        # Calculate sites built
        c_cols = [c for c in df.columns if c.startswith('c_')]
        x_cols = [c for c in df.columns if c.startswith('x_')]
        
        sites_time = (min_time[x_cols] > 0).sum()
        sites_cost = (min_cost[x_cols] > 0).sum()
        
        piles_time = min_time[c_cols].sum()
        piles_cost = min_cost[c_cols].sum()
        
        f.write(f"| 建设站点数量 | {sites_time} | {sites_cost} |\n")
        f.write(f"| 总充电桩数量 | {piles_time:.0f} | {piles_cost:.0f} |\n")
        f.write(f"| 平均单站桩数 | {piles_time/sites_time:.1f} | {piles_cost/sites_cost:.1f} |\n")


def generate_demand_dist():
    df = pd.read_csv(os.path.join(DATA_DIR, "data/processed/demand_points.csv"))
    
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='weight', discrete=True, color='orange', alpha=0.7)
    plt.title('以需求点权重分布', fontsize=16)
    plt.xlabel('权重等级', fontsize=14)
    plt.ylabel('需求点数量', fontsize=14)
    plt.grid( axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "demand_distribution.png"), dpi=300)
    print("Generated demand_distribution.png")

if __name__ == "__main__":
    generate_ev_forecast_chart()
    generate_pareto_chart()
    generate_demand_dist()
