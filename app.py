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

# --- 2. Sidebar Controls ---
st.sidebar.header("控制面板")

# Pareto Filtering (Optional)
cost_range = st.sidebar.slider("最大建设成本过滤 (RMB)", 
                               min_value=float(df_res['Z1_Cost_RMB'].min()), 
                               max_value=float(df_res['Z1_Cost_RMB'].max()), 
                               value=float(df_res['Z1_Cost_RMB'].max()))
                               
df_filtered = df_res[df_res['Z1_Cost_RMB'] <= cost_range]

st.sidebar.markdown(f"**当前可选方案数**: {len(df_filtered)} / {len(df_res)}")

# Solution Selection
selected_sol_id = st.sidebar.selectbox(
    "选择展示方案", 
    df_filtered['Solution_ID'].values,
    format_func=lambda x: f"方案 #{x} (成本: {df_filtered[df_filtered.Solution_ID==x]['Z1_Cost_RMB'].values[0]/1e6:.2f}M, 时间: {df_filtered[df_filtered.Solution_ID==x]['Z2_Time_Hours'].values[0]/1000:.1f}k h)"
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
        x="Z1_Cost_RMB", 
        y="Z2_Time_Hours", 
        hover_data=["Solution_ID"],
        color="Z1_Cost_RMB",
        color_continuous_scale="Viridis_r",
        labels={"Z1_Cost_RMB": "经济成本 (RMB)", "Z2_Time_Hours": "时间成本 (小时)"},
        title="经济成本 vs 时间成本"
    )
    
    # Highlight selected point
    fig.add_scatter(
        x=[sol_row['Z1_Cost_RMB']], 
        y=[sol_row['Z2_Time_Hours']], 
        mode='markers', 
        marker=dict(size=15, color='red', symbol='star'),
        name='当前选中'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("""
    **坐标轴说明**:
    - **X轴 (成本)**: 建设成本 + 设备成本 (越小越好)。
    - **Y轴 (时间)**: 全市用户每日总排队时间 + 总行驶时间 (越小越好)。
    """)

with col2:
    st.subheader("🗺️ 选址网络可视化")
    
    # Metrics
    m1, m2, m3, m4 = st.columns(4)
    
    # Extract Decision Variables
    x_cols = [c for c in df_res.columns if c.startswith('x_')]
    c_cols = [c for c in df_res.columns if c.startswith('c_')]
    
    # Parse vector
    x_vec = sol_row[x_cols].values.astype(int)
    c_vec = sol_row[c_cols].values.astype(int)
    
    # Calculate detailed metrics
    detailed_metrics = model_instance.evaluate_detailed(x_vec, c_vec)
    avg_wait_min = detailed_metrics['avg_wait_time_minutes'] if detailed_metrics else 0
    
    n_stations = np.sum(x_vec)
    n_piles = np.sum(c_vec) # Note: Limit is roughly checked here, but detailed_metrics has repaired C
    # Ideally use repaired C for consistency if available in DF? 
    # The DF stores "raw" genetic output, but let's trust sol_row.
    # Actually, evaluate_detailed returns repaired_c. Let's use that for accurate pile count display?
    # But sol_row is what is saved. Let's stick to saved for consistency, or update based on repair.
    # To avoid confusion, let's keep n_stations/n_piles from sol_row, 
    # but average wait time from detailed calc (which includes repair).
    
    avg_piles = n_piles / n_stations if n_stations > 0 else 0
    
    m1.metric("建设站数", f"{n_stations}")
    m2.metric("总充电桩数", f"{n_piles}")
    m3.metric("平均单站桩数", f"{avg_piles:.1f}")
    m4.metric("平均排队时间", f"{avg_wait_min:.1f} 分钟")
    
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
