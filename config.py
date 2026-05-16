# config.py

# AMap API Configuration
AMAP_KEY = "0f284c2ac389ac374716f0dc82385f85"  # Provided by User
AMAP_HOST = "https://restapi.amap.com/v3"

# Study Area Configuration
CENTER_CITY = "吉林市"
CENTER_KEYWORD = "吉林大街"
# 中心点:吉林大街(经吉昌邑/船营/龙潭/丰满四区交汇带)
CENTER_LOCATION = "126.567908,43.868001"
# 研究区域:以中心点为几何中心的 20×20 km 正方形(覆盖吉林市建成区核心)
STUDY_AREA_SIDE_KM = 20.0
# 网格化采集:把 20×20 km 切成 4×4=16 个 5×5 km 子格(单格半径 ~3.5 km,留余量取 4000 m)
GRID_DIVISIONS = 4
GRID_CELL_RADIUS = 4000  # 单格采集半径(米);单格对角线约 √2·2.5 ≈ 3.54 km,4 km 留余量保证不漏
# 兼容旧逻辑(单点采集时使用)
SEARCH_RADIUS = 10000

# Data Collection Keywords
DEMAND_KEYWORDS = "住宅区|写字楼|商场|政府机构"
DEMAND_TYPES = "120300|060100|190000|170000" # Residential, Mall, Gov, Office
CANDIDATE_KEYWORDS = "停车场|加油站|空地|充电站"
CANDIDATE_TYPES = "150900|010000|190000|070000" # Parking, Gas, Gov(open space?), Charging

# --- Economic Parameters (LCC Model - Annualized) ---
DISCOUNT_RATE = 0.08  # r: 8%
PROJECT_YEARS = 10    # n: 10 years

# 1. Fixed Cost Parameters (CAPEX)
# Land
# 充电站独立占地按"公用设施用地"分类,依据《吉林市人民政府关于公布实施吉林市城镇基准地价等
# 土地价格的通知》(2024-09-25 起施行),"交通运输用地、公用设施用地、绿地与开敞空间用地和
# 特殊用地等用地,参照工矿、仓储用地确定土地价格"。下方单价取附件3"工矿仓储用地基准地价"III级。
LAND_COST_PUBLIC_FACILITY = 587  # Yuan/m2 (吉林市 2024 工矿仓储 III级 基准地价)
LAND_COST_COMMERCIAL = 4822      # Yuan/m2 (商业服务业楼面价,仅留作对照,模型不使用)
LAND_COST_INDUSTRIAL = 377       # Yuan/m2 (旧值,保留)
LAND_AREA_PER_PILE = 30          # m2/pile (小车快充含通道,工程经验值 25-30 m²/桩)

# Equipment (Jilin Cold Weather Adapted)
CHARGER_COST_PER_PILE = 45500             # 120kW DC Dual Gun (Cold adapted, 裸设备价;公开样本 3-5 万)
HV_PACKAGE_COST_PER_STATION = 400000      # 站内高压侧总包/站: 1250kVA箱变本体 + 高低压柜 + 站内基础 + 站内电缆敷设
                                          # (公开配电工程样本 20-87 万,取中位偏低,寒区适配预留余量)

# Grid Connection (站外接入段:从 10kV 接入点到站界)
CABLE_COST_PER_METER = 1000      # 10kV Cable (含敷设、冻土开挖、回填、套管)
AVG_GRID_DISTANCE = 200          # 城区典型接入距离 (meters);旧值 500 偏长,改为 200

# Civil Engineering
CIVIL_COST_PER_PILE = 14000      # Construction + Snow shelter

# 2. Variable Cost Parameters (OPEX)
# Electricity (Peak-Valley)
ELEC_PRICE_PEAK = 1.25    # Yuan/kWh
ELEC_PRICE_VALLEY = 0.35  # Yuan/kWh
ELEC_PRICE_FLAT = 0.78    # Yuan/kWh
# Assumed Charging Profile: 30% Peak, 40% Valley, 30% Flat
AVG_ELEC_PRICE = 0.3 * ELEC_PRICE_PEAK + 0.4 * ELEC_PRICE_VALLEY + 0.3 * ELEC_PRICE_FLAT

# Maintenance
MAINTENANCE_RATE = 0.05   # 5% of Equipment Cost per year (includes snow removal)

# 3. Income / Subsidy
SUBSIDY_BUILD_CITY = 300  # Yuan/kW (Construction subsidy)
SUBSIDY_OP_STAR_2 = 0.20  # Yuan/kWh (Operation subsidy - 2 Star)
CHARGING_FEE_SERVICE = 0.6 # Service fee per kWh (Profit margin)

# --- Technical Parameters ---
MAX_PILES_PER_STATION = 20
MIN_PILES_PER_STATION = 5  # Minimum viable scale (prevent 1-pile stations)
AVG_POWER_PER_PILE = 120  # kW
AVG_SERVICE_RATE = 2.0    # cars/hour/pile (~30 mins per charge)
MAX_WAIT_TIME_MIN = 15    # 单站平均排队等待时间上限;参考 Zhang 等的不可接受解识别思想
ENFORCE_WAIT_TIME_LIMIT = True
ENFORCE_SERVICE_RADIUS = True
TOTAL_EV_FLOW = 4076      # Total daily demands within 20×20 km study area
                          # = 22600 EVs × 0.644 (城镇化率, 七普) × 0.28 (P_c)
                          # 全市 22600 辆 EV 中,按城镇化率分摊到建成区,再乘日均充电概率
# Optimization Parameters
N_DEMAND_CLUSTERS = 100   # 20×20 km 范围下,每簇覆盖 ~1.5 km(细分至街道尺度)
SERVICE_RADIUS_KM = 5.0
