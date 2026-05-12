import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
import plotly.express as px
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from src.objectives import OptimizationModel

# Page Config
st.set_page_config(layout="wide", page_title="吉林市电动汽车充电站选址优化系统")

# Title
st.title("🔋 吉林市电动汽车充电站选址优化系统")

# --- 1. Data Loading ---
@st.cache_data
def load_data():
    try:
        # Optimization Results
        df_res = pd.read_csv('results/pareto_solutions.csv')
        df_res['Solution_ID'] = df_res.index
        df_res['Z1_Cost_Wan'] = df_res['Z1_Cost_RMB'] / 1e4  # 年化(保留作对照)

        # Base Data
        df_demand = pd.read_csv('data/standardized/Do_demand_table.csv')
        df_candidate = pd.read_csv('data/standardized/Cj_candidate_table.csv')
        df_od = pd.read_csv('data/standardized/Dij_od_table.csv')

        return df_res, df_demand, df_candidate, df_od
    except FileNotFoundError as e:
        st.error(f"Data file not found: {e}")
        return None, None, None, None

df_res, df_demand, df_candidate, df_od = load_data()

if df_res is None:
    st.stop()

# Initialize Model for re-calculation/assignment logic if needed
@st.cache_resource
def get_model_instance():
    return OptimizationModel()

model_instance = get_model_instance()

# 预计算每个 Pareto 解的"一次性投资"等指标(用于直观展示)
@st.cache_data
def enrich_with_capex(_model, df):
    x_cols = [c for c in df.columns if c.startswith('x_')]
    c_cols = [c for c in df.columns if c.startswith('c_')]
    rows = []
    for _, r in df.iterrows():
        x_vec = r[x_cols].values.astype(int)
        c_vec = r[c_cols].values.astype(int)
        d = _model.evaluate_detailed(x_vec, c_vec) or {}
        rows.append({
            'Solution_ID': r['Solution_ID'],
            'Capex_Total_Wan':   d.get('capex_total', 0) / 1e4,
            'Capex_Subsidy_Wan': d.get('subsidy_total', 0) / 1e4,
            'Capex_Net_Wan':     d.get('capex_net', 0) / 1e4,
            'Opex_Maint_Wan_Yr': d.get('opex_maint_annual', 0) / 1e4,
            'Avg_Wait_Min':      d.get('avg_wait_time_minutes', 0),
            'Avg_Travel_Min':    d.get('avg_travel_time_minutes', 0),
        })
    return pd.DataFrame(rows)

df_capex = enrich_with_capex(model_instance, df_res)
df_res = df_res.merge(df_capex, on='Solution_ID')

# 剔除排队溃缩端点(Z2 > 5000h 视为 ρ→1 不可用解)
n_before = len(df_res)
df_res = df_res[df_res['Z2_Time_Hours'] <= 5000].reset_index(drop=True)
n_dropped = n_before - len(df_res)
if n_dropped > 0:
    st.sidebar.caption(f"⚠️ 已剔除 {n_dropped} 个排队溃缩端点 (Z₂ > 5000 h)")

# --- 2. Sidebar Controls ---
st.sidebar.header("控制面板")

# Pareto Filtering (按一次性净投资过滤)
cost_min_wan = float(df_res['Capex_Net_Wan'].min())
cost_max_wan = float(df_res['Capex_Net_Wan'].max())
cost_range_wan = st.sidebar.slider("按预算筛选(一次性净投资上限,万元)",
                                   min_value=cost_min_wan,
                                   max_value=cost_max_wan,
                                   value=cost_max_wan,
                                   step=10.0,
                                   format="%.0f")

df_filtered = df_res[df_res['Capex_Net_Wan'] <= cost_range_wan]

st.sidebar.markdown(f"**当前可选方案数**: {len(df_filtered)} / {len(df_res)}")

# Solution Selection
selected_sol_id = st.sidebar.selectbox(
    "选择展示方案",
    df_filtered['Solution_ID'].values,
    format_func=lambda x: (
        f"方案 #{x} ("
        f"投资 {df_filtered[df_filtered.Solution_ID==x]['Capex_Net_Wan'].values[0]:.0f} 万, "
        f"时间 {df_filtered[df_filtered.Solution_ID==x]['Z2_Time_Hours'].values[0]/1000:.1f}k h)"
    )
)

# Get selected solution row
sol_row = df_res[df_res['Solution_ID'] == selected_sol_id].iloc[0]

# --- 3. Layout ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📊 帕累托前沿 (多目标权衡)")
    
    # Plot using Plotly
    fig = px.scatter(
        df_res,
        x="Capex_Net_Wan",
        y="Z2_Time_Hours",
        hover_data=["Solution_ID", "Capex_Total_Wan", "Capex_Subsidy_Wan"],
        color="Capex_Net_Wan",
        color_continuous_scale="Viridis_r",
        labels={
            "Capex_Net_Wan": "一次性净投资 (万元)",
            "Z2_Time_Hours": "时间成本 (小时/天)",
            "Capex_Total_Wan": "总投资(万元)",
            "Capex_Subsidy_Wan": "建设补贴(万元)",
        },
        title="一次性投资 vs 用户时间成本"
    )

    # Highlight selected point
    fig.add_scatter(
        x=[sol_row['Capex_Net_Wan']],
        y=[sol_row['Z2_Time_Hours']],
        mode='markers',
        marker=dict(size=15, color='red', symbol='star'),
        name='当前选中'
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info("""
    **坐标轴说明**:
    - **X 轴 (一次性净投资)**: 总建设投资 (土地 + 电网接入 + 设备 + 土建) − 政府建设补贴。单位:万元。
    - **Y 轴 (用户时间成本)**: 全市每日总排队时间 + 总行驶时间(M/M/c 排队模型)。单位:小时/天。
    - 电费 / 维护费 / 用户充电服务费均不计入此处(项目设施成本视角)。
    """)

with col2:
    st.subheader("🗺️ 选址网络可视化")
    
    # Metrics — 第一行 KPI
    m0, m1, m2, m3, m4 = st.columns(5)

    # Extract Decision Variables
    x_cols = [c for c in df_res.columns if c.startswith('x_')]
    c_cols = [c for c in df_res.columns if c.startswith('c_')]

    # Parse vector
    x_vec = sol_row[x_cols].values.astype(int)
    c_vec = sol_row[c_cols].values.astype(int)

    # Calculate detailed metrics
    detailed_metrics = model_instance.evaluate_detailed(x_vec, c_vec)
    avg_wait_min = detailed_metrics['avg_wait_time_minutes'] if detailed_metrics else 0

    n_stations = int(np.sum(x_vec))
    n_piles = int(np.sum(c_vec))
    avg_piles = n_piles / n_stations if n_stations > 0 else 0

    m0.metric("一次性净投资", f"{sol_row['Capex_Net_Wan']:.0f} 万元",
              help=f"总投资 {sol_row['Capex_Total_Wan']:.0f} 万 − 建设补贴 {sol_row['Capex_Subsidy_Wan']:.0f} 万")
    m1.metric("建设站数", f"{n_stations}")
    m2.metric("总充电桩数", f"{n_piles}")
    m3.metric("平均单站桩数", f"{avg_piles:.1f}")
    m4.metric("平均排队时间", f"{avg_wait_min:.1f} 分钟")

    # Metrics — 第二行 (附加财务/运营信息)
    m5, m6, m7, m8 = st.columns(4)
    m5.metric("总建设投资(含补贴前)", f"{sol_row['Capex_Total_Wan']:.0f} 万元")
    m6.metric("政府补贴", f"-{sol_row['Capex_Subsidy_Wan']:.0f} 万元")
    m7.metric("年维护费 OPEX", f"{sol_row['Opex_Maint_Wan_Yr']:.1f} 万元/年")
    m8.metric("等效年化成本", f"{sol_row['Z1_Cost_Wan']:.0f} 万元/年",
              help="按 r=8%、n=10 年 CRF 折算的 LCC 年化口径(论文 Z1)")
    
    # --- Map Construction ---
    # Center map
    center_lat = df_demand['latitude'].mean()
    center_lon = df_demand['longitude'].mean()
    
    m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles="CartoDB positron")
    
    # 1. Draw Assignments (Lines)
    open_candidate_ids = [i for i, open in enumerate(x_vec) if open == 1]
    
    if len(open_candidate_ids) > 0:
        for idx, row in df_demand.iterrows():
            d_loc = (row['latitude'], row['longitude'])
            
            # Find closest open station
            best_dist = float('inf')
            best_cand_id = -1
            
            for cid in open_candidate_ids:
                dist = model_instance.dist_matrix[idx, cid]
                if dist < best_dist:
                    best_dist = dist
                    best_cand_id = cid
            
            if best_cand_id != -1 and best_dist < 1000: # Valid assignment
                # Draw Line
                c_row = df_candidate.iloc[best_cand_id]
                c_loc = (c_row['latitude'], c_row['longitude'])
                
                # Add line
                folium.PolyLine(
                    locations=[d_loc, c_loc],
                    color='blue',
                    weight=0.5,
                    opacity=0.3
                ).add_to(m)

    # 2. Draw Demand Points
    for idx, row in df_demand.iterrows():
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=3,
            color='blue',
            fill=True,
            fill_opacity=0.6,
            popup=f"需求点 {row['demand_id']}: {row['predicted_lambda']:.1f} 次/小时"
        ).add_to(m)
        
    # 3. Draw Candidate Sites
    for idx, row in df_candidate.iterrows():
        is_open = x_vec[idx] == 1
        n_p = c_vec[idx]
        
        if is_open:
            folium.Marker(
                location=[row['latitude'], row['longitude']],
                icon=folium.Icon(color='red', icon='charging-station', prefix='fa'),
                tooltip=f"站点 {idx}: {n_p} 个桩"
            ).add_to(m)
        else:
            folium.CircleMarker(
                location=[row['latitude'], row['longitude']],
                radius=2,
                color='gray',
                fill=True,
                fill_opacity=0.2,
                popup=f"候选点 {idx} (未选)"
            ).add_to(m)

    st_folium(m, width=None, height=500)

st.markdown("---")
st.markdown("Developed by Antigravity AI")
