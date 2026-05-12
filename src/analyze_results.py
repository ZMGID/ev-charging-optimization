import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
import folium
from math import factorial

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.objectives import OptimizationModel
from src.queueing import calculate_waiting_time

# Configure plotting
# macOS typically has 'Heiti TC' or 'PingFang SC'
plt.rcParams['font.sans-serif'] = ['Heiti TC', 'PingFang SC', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid", {'font.sans-serif': ['Heiti TC', 'PingFang SC', 'Arial Unicode MS']})

OUTPUT_DIR = "results/analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def analyze_clustering():
    print("--- 1. Analyzing Spatial Clustering ---")
    df_demand = pd.read_csv('data/standardized/Do_demand_table.csv')
    df_candidate = pd.read_csv('data/standardized/Cj_candidate_table.csv')
    
    plt.figure(figsize=(10, 8))
    # Plot Demand (Size = lambda, Color = Blue)
    plt.scatter(df_demand['longitude'], df_demand['latitude'], 
                s=df_demand['predicted_lambda']*10, c='blue', alpha=0.6, label='需求聚类点')
    
    # Plot Candidate (Color = Red)
    plt.scatter(df_candidate['longitude'], df_candidate['latitude'], 
                c='red', marker='^', s=50, label='候选站点')
    
    plt.title(f"空间分布: {len(df_demand)} 个需求点 vs {len(df_candidate)} 个候选站")
    plt.legend()
    plt.xlabel("经度")
    plt.ylabel("纬度")
    plt.savefig(f"{OUTPUT_DIR}/spatial_distribution.png", dpi=300)
    plt.close()
    print("Saved spatial_distribution.png")
    
    # Save Stats
    stats = {
        "总需求 (每日)": df_demand['predicted_lambda'].sum() * 24, # Assuming lambda is hourly
        "最大单点需求 (每小时)": df_demand['predicted_lambda'].max(),
        "平均单点需求 (每小时)": df_demand['predicted_lambda'].mean(),
    }
    pd.DataFrame([stats]).to_csv(f"{OUTPUT_DIR}/demand_stats.csv", index=False)

def analyze_mmc_model():
    print("--- 2. Analyzing M/M/c Model ---")
    # Plot Wq vs Rho for c=10, 20
    rhos = np.linspace(0.01, 0.99, 100)
    mu = config.AVG_SERVICE_RATE
    
    plt.figure(figsize=(10, 6))
    
    for c in [5, 10, 20]:
        wq_list = []
        for rho in rhos:
            lam = rho * c * mu
            wq = calculate_waiting_time(lam, mu, c)
            wq_list.append(wq * 60) # Minutes
        plt.plot(rhos, wq_list, label=f'c={c} 桩')
        
    plt.title("M/M/c 排队等待时间敏感度分析")
    plt.xlabel("利用率 (Rho)")
    plt.ylabel("平均等待时间 (分钟)")
    plt.axhline(60, color='r', linestyle='--', label='1小时阈值')
    plt.legend()
    plt.ylim(0, 180)
    plt.savefig(f"{OUTPUT_DIR}/mmc_sensitivity.png", dpi=300)
    plt.close()
    print("Saved mmc_sensitivity.png")

def analyze_pareto_solutions():
    print("--- 3. Analyzing Pareto Solutions ---")
    try:
        df = pd.read_csv('results/pareto_solutions.csv')
    except:
        print("No pareto solutions found.")
        return

    # 调用 evaluate_detailed 为每个解算一次性净投资 (万元)
    from src.objectives import OptimizationModel
    m = OptimizationModel()
    x_cols = [c for c in df.columns if c.startswith('x_')]
    c_cols = [c for c in df.columns if c.startswith('c_')]
    capex_net_wan = []
    for _, r in df.iterrows():
        x_vec = r[x_cols].values.astype(int)
        c_vec = r[c_cols].values.astype(int)
        d = m.evaluate_detailed(x_vec, c_vec) or {}
        capex_net_wan.append(d.get('capex_net', 0) / 1e4)
    df = df.assign(Capex_Net_Wan=capex_net_wan)

    # 剔除排队溃缩的极端异常点(Z2 > 5000 h 视为 ρ→1 触发的不可用解,绘图前舍弃)
    n_before = len(df)
    df_plot = df[df['Z2_Time_Hours'] <= 5000].copy()
    n_drop = n_before - len(df_plot)
    if n_drop > 0:
        print(f"  Dropped {n_drop} collapse-tail solution(s) with Z2>5000h before plotting")

    # Scatter Plot — 横轴一次性净投资(万元),纵轴日总耗时(小时)
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(df_plot['Capex_Net_Wan'], df_plot['Z2_Time_Hours'],
                          c=df_plot['Capex_Net_Wan'], cmap='viridis_r', s=50)
    plt.colorbar(scatter, label='一次性净投资 (万元)')
    plt.xlabel("一次性净投资 $Z_1$ (万元,扣建设补贴)")
    plt.ylabel("系统日总耗时 $Z_2$ (小时/天)")
    plt.title("帕累托前沿: 一次性净投资 vs 用户时间成本")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/pareto_front.png", dpi=300)
    plt.close()
    print("Saved pareto_front.png")

def detailed_solution_diagnosis(sol_idx=0):
    print(f"--- 4. Diagnosing Solution #{sol_idx} ---")
    try:
        df = pd.read_csv('results/pareto_solutions.csv')
        sol = df.iloc[sol_idx]
    except:
        return

    model = OptimizationModel()
    
    # Parse decision variables
    x_cols = [c for c in df.columns if c.startswith('x_')]
    c_cols = [c for c in df.columns if c.startswith('c_')]
    
    x = sol[x_cols].values.astype(int)
    c = sol[c_cols].values.astype(int)
    
    # 1. Re-run assignment logic manually to inspect loads
    open_indices = np.where(x == 1)[0]
    station_loads = {idx: 0.0 for idx in open_indices}
    station_assignments = {idx: [] for idx in open_indices}
    
    # Assign demands
    for i in range(model.n_demands):
        dists = model.dist_matrix[i, open_indices]
        closest_local = np.argmin(dists)
        closest_global = open_indices[closest_local]
        
        flow = model.lambdas[i]
        station_loads[closest_global] += flow
        station_assignments[closest_global].append((i, flow))
        
    # 2. Analyze Stations
    report_data = []
    
    print(f"Solution #{sol_idx} Analysis:")
    print(f"Cost (Z1): {sol['Z1_Cost_RMB']:,.0f} RMB")
    print(f"Total Time (Z2): {sol['Z2_Time_Hours']:,.0f} Hours")
    
    # Use detailed evaluation for system-wide metrics
    details = model.evaluate_detailed(x, c)
    if details:
        print(f"Average Waiting Time: {details['avg_wait_time_minutes']:.2f} Minutes")
        print(f"Average Travel Time: {details['avg_travel_time_minutes']:.2f} Minutes")
    
    for idx in open_indices:
        lam = station_loads[idx]
        piles = c[idx]
        mu = config.AVG_SERVICE_RATE
        capacity = piles * mu
        rho = lam / capacity if capacity > 0 else 999
        
        wq = calculate_waiting_time(lam, mu, piles)
        
        status = "OK"
        if rho >= 1.0: status = "UNSTABLE (Rho>=1)"
        elif wq > 1.0: status = "CONGESTED (Wait>1h)"
        
        report_data.append({
            "Station_ID": idx,
            "Piles": piles,
            "Arrival_Rate (cars/h)": round(lam, 2),
            "Capacity (cars/h)": round(capacity, 2),
            "Utilization (Rho)": round(rho, 2),
            "Wait_Time (hours)": round(wq, 2),
            "Status": status
        })
    
    df_report = pd.DataFrame(report_data)
    df_report.to_csv(f"{OUTPUT_DIR}/solution_{sol_idx}_breakdown.csv", index=False)
    print(df_report)
    print(f"Saved station breakdown to {OUTPUT_DIR}/solution_{sol_idx}_breakdown.csv")

if __name__ == "__main__":
    analyze_clustering()
    analyze_mmc_model()
    analyze_pareto_solutions()
    detailed_solution_diagnosis(0) # Analyze the first solution (usually min Cost or min Time depending on sort)
    # detailed_solution_diagnosis(-1) # Analyze the other end
