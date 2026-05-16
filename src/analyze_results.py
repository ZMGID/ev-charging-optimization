import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
import io
import math
import shutil
import folium
import requests
from PIL import Image
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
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
THESIS_IMG_DIR = "LWBX/images"
os.makedirs(THESIS_IMG_DIR, exist_ok=True)
BASELINE_PARETO_PATH = "results/pareto_solutions_before_wait_repair.csv"

plt.rcParams['font.sans-serif'] = ['Heiti TC', 'PingFang SC', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def get_study_bbox():
    lon0, lat0 = map(float, config.CENTER_LOCATION.split(','))
    half = config.STUDY_AREA_SIDE_KM / 2.0
    deg_lat = half / 111.0
    deg_lon = half / (111.0 * math.cos(math.radians(lat0)))
    return lon0 - deg_lon, lon0 + deg_lon, lat0 - deg_lat, lat0 + deg_lat


def fetch_static_map(lon_min, lat_min, lon_max, lat_max, zoom=12):
    lon_center = (lon_min + lon_max) / 2
    lat_center = (lat_min + lat_max) / 2
    params = {
        "location": f"{lon_center},{lat_center}",
        "zoom": zoom,
        "size": "1024*1024",
        "scale": 2,
        "key": config.AMAP_KEY,
    }
    try:
        response = requests.get(
            "https://restapi.amap.com/v3/staticmap",
            params=params,
            timeout=10,
        )
        if response.status_code == 200:
            return Image.open(io.BytesIO(response.content))
    except Exception as exc:
        print(f"  Static map fetch failed: {exc}")
    return None


def get_decision_columns(df):
    x_cols = [c for c in df.columns if c.startswith('x_')]
    c_cols = [c for c in df.columns if c.startswith('c_')]
    return x_cols, c_cols


def pareto_metrics(df, model):
    x_cols, c_cols = get_decision_columns(df)
    records = []
    for sol_idx, row in df.iterrows():
        x_vec = row[x_cols].values.astype(int)
        c_vec = row[c_cols].values.astype(int)
        details = model.evaluate_detailed(x_vec.copy(), c_vec.copy())
        if details is None:
            records.append({
                "Solution_ID": sol_idx,
                "feasible": False,
                "Z1_Cost_Wan": row['Z1_Cost_RMB'] / 1e4,
                "Z2_Time_Hours": row['Z2_Time_Hours'],
            })
            continue

        repaired_x = details['repaired_x']
        repaired_c = details['repaired_c']
        open_mask = repaired_x == 1
        records.append({
            "Solution_ID": sol_idx,
            "feasible": True,
            "Z1_Cost_Wan": row['Z1_Cost_RMB'] / 1e4,
            "Z2_Time_Hours": row['Z2_Time_Hours'],
            "Capex_Total_Wan": details['capex_total'] / 1e4,
            "Capex_Subsidy_Wan": details['subsidy_total'] / 1e4,
            "Capex_Net_Wan": details['capex_net'] / 1e4,
            "Opex_Maint_Wan_Yr": details['opex_maint_annual'] / 1e4,
            "Avg_Wait_Min": details['avg_wait_time_minutes'],
            "Avg_Travel_Min": details['avg_travel_time_minutes'],
            "Max_Station_Wait_Min": details['max_station_wait_minutes'],
            "Coverage_OK": details['coverage_ok'],
            "Coverage_Repairs": details['coverage_repairs'],
            "Data_Radius_Exceptions": len(details.get('data_radius_exceptions', [])),
            "Data_Radius_Repairs": details.get('data_radius_repairs', 0),
            "Wait_Repairs": details['wait_repairs'],
            "Stations": int(repaired_x.sum()),
            "Piles": int(repaired_c[open_mask].sum()),
            "Avg_Piles_Per_Station": float(repaired_c[open_mask].mean()) if open_mask.any() else 0.0,
        })
    metrics = pd.DataFrame(records)
    metrics.to_csv(f"{OUTPUT_DIR}/pareto_diagnostics.csv", index=False)
    return metrics


def select_representative_solutions(metrics):
    feasible = metrics[metrics['feasible']].copy()
    if feasible.empty:
        return pd.DataFrame()

    cost_span = feasible['Capex_Net_Wan'].max() - feasible['Capex_Net_Wan'].min()
    time_span = feasible['Z2_Time_Hours'].max() - feasible['Z2_Time_Hours'].min()
    feasible['n_cost'] = 0 if cost_span == 0 else (
        (feasible['Capex_Net_Wan'] - feasible['Capex_Net_Wan'].min()) / cost_span
    )
    feasible['n_time'] = 0 if time_span == 0 else (
        (feasible['Z2_Time_Hours'] - feasible['Z2_Time_Hours'].min()) / time_span
    )

    selections = [
        ("时间优先方案 A", feasible['Z2_Time_Hours'].idxmin(), "min_time"),
        ("服务偏好方案", (0.25 * feasible['n_cost'] + 0.75 * feasible['n_time']).idxmin(), "weighted_time"),
        ("均衡折中方案 C", np.sqrt(feasible['n_cost'] ** 2 + feasible['n_time'] ** 2).idxmin(), "utopia_knee"),
        ("成本偏好方案", (0.75 * feasible['n_cost'] + 0.25 * feasible['n_time']).idxmin(), "weighted_cost"),
        ("成本优先方案 B", feasible['Capex_Net_Wan'].idxmin(), "min_cost"),
    ]

    rows = []
    used = set()
    for label, idx, method in selections:
        row = feasible.loc[idx].copy()
        if int(row['Solution_ID']) in used and method not in {"min_time", "min_cost"}:
            continue
        used.add(int(row['Solution_ID']))
        row['方案'] = label
        row['选择方法'] = method
        rows.append(row)

    reps = pd.DataFrame(rows)
    cols = [
        "方案", "选择方法", "Solution_ID", "Capex_Net_Wan", "Capex_Total_Wan",
        "Capex_Subsidy_Wan", "Z1_Cost_Wan", "Z2_Time_Hours", "Avg_Wait_Min",
        "Avg_Travel_Min", "Max_Station_Wait_Min", "Stations", "Piles",
        "Avg_Piles_Per_Station",
    ]
    reps = reps[cols]
    reps.to_csv(f"{OUTPUT_DIR}/representative_solutions.csv", index=False)
    return reps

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

    m = OptimizationModel()
    metrics = pareto_metrics(df, m)
    reps = select_representative_solutions(metrics)
    df_plot = metrics[metrics['feasible']].copy()

    # Scatter Plot — 横轴一次性净投资(万元),纵轴日总耗时(小时)
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(df_plot['Capex_Net_Wan'], df_plot['Z2_Time_Hours'],
                          c=df_plot['Capex_Net_Wan'], cmap='viridis_r', s=55,
                          edgecolor='white', linewidth=0.4)
    if not reps.empty:
        for _, r in reps.iterrows():
            plt.scatter(r['Capex_Net_Wan'], r['Z2_Time_Hours'],
                        s=140, facecolor='none', edgecolor='crimson',
                        linewidth=1.6, zorder=5)
            plt.annotate(str(r['方案']).split()[0],
                         (r['Capex_Net_Wan'], r['Z2_Time_Hours']),
                         textcoords="offset points", xytext=(6, 6),
                         fontsize=9, color='crimson')
    plt.colorbar(scatter, label='一次性净投资 (万元)')
    plt.xlabel("一次性净投资 $Z_1$ (万元,扣建设补贴)")
    plt.ylabel("系统日总耗时 $Z_2$ (小时/天)")
    plt.title(f"工程可接受 Pareto 前沿: Wq≤{config.MAX_WAIT_TIME_MIN} min")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/pareto_front.png", dpi=300)
    shutil.copyfile(f"{OUTPUT_DIR}/pareto_front.png", f"{THESIS_IMG_DIR}/pareto_front.png")
    plt.close()
    print("Saved pareto_front.png")
    return metrics, reps


def select_compromise_solution(df, model):
    """Select the knee solution used as Solution C in the thesis."""
    reps_path = f"{OUTPUT_DIR}/representative_solutions.csv"
    if os.path.exists(reps_path):
        reps = pd.read_csv(reps_path)
    else:
        reps = select_representative_solutions(pareto_metrics(df, model))
    if not reps.empty and (reps['方案'] == '均衡折中方案 C').any():
        return int(reps.loc[reps['方案'] == '均衡折中方案 C', 'Solution_ID'].iloc[0])
    return int(df['Z2_Time_Hours'].idxmin())


def draw_capacity_bars(ax, lon, lat, piles, max_piles, lon_span, lat_span):
    levels = max(1, int(math.ceil(piles / 2)))
    max_levels = max(1, int(math.ceil(max_piles / 2)))
    bar_width = lon_span * 0.0105
    bar_height = lat_span * 0.0062
    gap = lat_span * 0.0008
    x0 = lon + lon_span * 0.010
    y0 = lat - levels * (bar_height + gap) / 2

    for k in range(levels):
        alpha = 0.58 + 0.42 * (k + 1) / max_levels
        rect = Rectangle(
            (x0, y0 + k * (bar_height + gap)),
            bar_width,
            bar_height,
            facecolor='#1677ff',
            edgecolor='white',
            linewidth=0.55,
            alpha=alpha,
            zorder=7,
        )
        ax.add_patch(rect)


def draw_station_symbol(ax, lon, lat, lon_span, lat_span):
    icon_w = lon_span * 0.010
    icon_h = lat_span * 0.016
    x0 = lon - icon_w / 2
    y0 = lat - icon_h / 2
    body = Rectangle(
        (x0, y0),
        icon_w,
        icon_h,
        facecolor='white',
        edgecolor='white',
        linewidth=0.4,
        zorder=8,
    )
    window = Rectangle(
        (x0 + icon_w * 0.22, y0 + icon_h * 0.58),
        icon_w * 0.56,
        icon_h * 0.26,
        facecolor='#0a8f2a',
        edgecolor='#0a8f2a',
        linewidth=0.3,
        zorder=9,
    )
    ax.add_patch(body)
    ax.add_patch(window)
    ax.plot(
        [x0 + icon_w * 0.50, x0 + icon_w * 0.50],
        [y0 + icon_h * 0.12, y0 + icon_h * 0.34],
        color='#0a8f2a',
        linewidth=1.7,
        zorder=9,
    )
    ax.plot(
        [x0 + icon_w * 0.35, x0 + icon_w * 0.65],
        [y0 + icon_h * 0.12, y0 + icon_h * 0.12],
        color='#0a8f2a',
        linewidth=1.7,
        zorder=9,
    )


def plot_solution_layout(sol_idx=None):
    print("--- 4. Plotting selected solution layout ---")
    df_res = pd.read_csv('results/pareto_solutions.csv')
    df_demand = pd.read_csv('data/standardized/Do_demand_table.csv')
    df_candidate = pd.read_csv('data/standardized/Cj_candidate_table.csv')
    model = OptimizationModel()

    if sol_idx is None:
        sol_idx = select_compromise_solution(df_res, model)

    x_cols = [c for c in df_res.columns if c.startswith('x_')]
    c_cols = [c for c in df_res.columns if c.startswith('c_')]
    sol = df_res.iloc[sol_idx]
    x_vec = sol[x_cols].values.astype(int)
    c_vec = sol[c_cols].values.astype(int)
    details = model.evaluate_detailed(x_vec.copy(), c_vec.copy()) or {}
    x_repaired = details.get('repaired_x', x_vec)
    c_repaired = details.get('repaired_c', c_vec)

    open_idx = np.where(x_repaired == 1)[0]
    selected = df_candidate.iloc[open_idx].copy()
    selected['piles'] = c_repaired[open_idx].astype(int)

    lon_min, lon_max, lat_min, lat_max = get_study_bbox()
    lon_pad = (lon_max - lon_min) * 0.025
    lat_pad = (lat_max - lat_min) * 0.025
    lon_min -= lon_pad
    lon_max += lon_pad
    lat_min -= lat_pad
    lat_max += lat_pad
    lon_span = lon_max - lon_min
    lat_span = lat_max - lat_min

    fig, ax = plt.subplots(figsize=(11.2, 10.2))
    ax.set_facecolor('#f7faf9')
    basemap = fetch_static_map(lon_min, lat_min, lon_max, lat_max, zoom=12)
    if basemap is not None:
        ax.imshow(
            basemap,
            extent=[lon_min, lon_max, lat_min, lat_max],
            aspect='auto',
            alpha=0.64,
            zorder=0,
        )

    demand_sizes = 18 + 5.5 * df_demand['predicted_lambda']
    ax.scatter(
        df_demand['longitude'],
        df_demand['latitude'],
        s=demand_sizes,
        c='#e51616',
        edgecolors='white',
        linewidths=0.45,
        alpha=0.9,
        label='需求节点',
        zorder=4,
    )

    ax.scatter(
        selected['longitude'],
        selected['latitude'],
        s=520,
        c='#0a8f2a',
        edgecolors='white',
        linewidths=2.0,
        label='充电站',
        zorder=6,
    )
    ax.scatter(
        selected['longitude'],
        selected['latitude'],
        s=170,
        marker='s',
        c='white',
        edgecolors='white',
        linewidths=0.7,
        zorder=7,
    )
    for _, row in selected.iterrows():
        draw_station_symbol(
            ax,
            row['longitude'],
            row['latitude'],
            lon_span,
            lat_span,
        )
        draw_capacity_bars(
            ax,
            row['longitude'],
            row['latitude'],
            int(row['piles']),
            config.MAX_PILES_PER_STATION,
            lon_span,
            lat_span,
        )

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_xlabel('经度', fontsize=12)
    ax.set_ylabel('纬度', fontsize=12)
    ax.set_title(
        f"均衡折中方案 C 的充电站选址与容量配置 (Pareto 解 #{sol_idx})",
        fontsize=16,
        pad=12,
    )
    ax.grid(True, linestyle='--', linewidth=0.4, alpha=0.3)

    demand_handle = Line2D(
        [0], [0], marker='o', color='none', label='需求节点',
        markerfacecolor='#e51616', markeredgecolor='white', markersize=8,
    )
    station_handle = Line2D(
        [0], [0], marker='o', color='none', label='充电站',
        markerfacecolor='#0a8f2a', markeredgecolor='white', markersize=12,
    )
    capacity_handle = Rectangle(
        (0, 0), 1, 1, facecolor='#1677ff', edgecolor='white',
        label='容量等级(1格=2个桩)',
    )
    legend = ax.legend(
        handles=[demand_handle, station_handle, capacity_handle],
        loc='lower left',
        frameon=True,
        framealpha=0.93,
        facecolor='white',
        edgecolor='#b6d9ef',
        fontsize=11,
    )
    legend.get_frame().set_boxstyle('Square')

    info = (
        f"站点 {len(selected)} 座 | 充电桩 {int(selected['piles'].sum())} 个 | "
        f"净投资 {details.get('capex_net', 0) / 1e4:.0f} 万元 | "
        f"Z2 {sol['Z2_Time_Hours']:.0f} h/天"
    )
    ax.text(
        0.99,
        0.065,
        "蓝色容量条: 1格=2个充电桩, 奇数桩数向上取整",
        transform=ax.transAxes,
        ha='right',
        va='bottom',
        fontsize=10.5,
        color='#1f2933',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                  edgecolor='#d8e2ec', alpha=0.92),
        zorder=10,
    )
    ax.text(
        0.99,
        0.015,
        info,
        transform=ax.transAxes,
        ha='right',
        va='bottom',
        fontsize=10.5,
        color='#1f2933',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                  edgecolor='#d8e2ec', alpha=0.92),
        zorder=10,
    )

    plt.tight_layout()
    out = f"{OUTPUT_DIR}/solution_c_layout.png"
    thesis_out = f"{THESIS_IMG_DIR}/solution_c_layout.png"
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    shutil.copyfile(out, thesis_out)
    print(f"Saved solution layout to {out} and {thesis_out}")


def plot_before_after_pareto():
    if not os.path.exists(BASELINE_PARETO_PATH) or not os.path.exists('results/pareto_solutions.csv'):
        return

    old_df = pd.read_csv(BASELINE_PARETO_PATH)
    new_df = pd.read_csv('results/pareto_solutions.csv')

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        old_df['Z1_Cost_RMB'] / 1e4, old_df['Z2_Time_Hours'],
        s=42, c='#9aa5b1', alpha=0.42, label='优化前 Pareto 解'
    )
    ax.scatter(
        new_df['Z1_Cost_RMB'] / 1e4, new_df['Z2_Time_Hours'],
        s=58, c='#0b7285', alpha=0.88, edgecolor='white',
        linewidth=0.4, label='优化后工程可接受解'
    )
    ax.axhline(3000, color='#c92a2a', linestyle='--', linewidth=1.0,
               alpha=0.65, label='原后处理阈值 Z2=3000 h')
    ax.set_xlabel("年化 $Z_1$ (万元/年)")
    ax.set_ylabel("系统日总耗时 Z2 (小时/天)")
    ax.set_title("等待时间约束修复前后 Pareto 前沿对比")
    ax.grid(True, alpha=0.3)
    ax.legend(framealpha=0.9)
    plt.tight_layout()
    out = f"{OUTPUT_DIR}/pareto_before_after.png"
    plt.savefig(out, dpi=300)
    plt.close()
    shutil.copyfile(out, f"{THESIS_IMG_DIR}/pareto_before_after.png")
    print("Saved pareto_before_after.png")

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
    
    print(f"Solution #{sol_idx} Analysis:")
    print(f"Cost (Z1): {sol['Z1_Cost_RMB']:,.0f} RMB")
    print(f"Total Time (Z2): {sol['Z2_Time_Hours']:,.0f} Hours")
    
    # Use detailed evaluation for system-wide metrics
    details = model.evaluate_detailed(x, c)
    if details:
        print(f"Average Waiting Time: {details['avg_wait_time_minutes']:.2f} Minutes")
        print(f"Average Travel Time: {details['avg_travel_time_minutes']:.2f} Minutes")
    else:
        return

    open_indices = np.where(details['repaired_x'] == 1)[0]
    station_loads = details['station_demands']
    c_repaired = details['repaired_c']

    report_data = []
    
    for idx in open_indices:
        lam = station_loads[idx]
        piles = c_repaired[idx]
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
    plot_before_after_pareto()
    plot_solution_layout()
    detailed_solution_diagnosis(0) # Analyze the first solution (usually min Cost or min Time depending on sort)
    # detailed_solution_diagnosis(-1) # Analyze the other end
