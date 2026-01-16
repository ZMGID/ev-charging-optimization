# config.py

# AMap API Configuration
AMAP_KEY = "0f284c2ac389ac374716f0dc82385f85"  # Provided by User
AMAP_HOST = "https://restapi.amap.com/v3"

# Study Area Configuration
CENTER_CITY = "吉林市"
CENTER_KEYWORD = "吉林市人民政府"
CENTER_LOCATION = "126.549719,43.838132" # Validated
SEARCH_RADIUS = 10000  # 10km in meters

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
LAND_COST_COMMERCIAL = 4822  # Yuan/m2
LAND_COST_INDUSTRIAL = 377   # Yuan/m2
LAND_AREA_PER_PILE = 50      # m2/pile

# Equipment (Jilin Cold Weather Adapted)
CHARGER_COST_PER_PILE = 45500  # 120kW DC Dual Gun (Cold adapted)
BOX_TRANSFORMER_COST = 550000  # 1250kVA Transformer per station

# Grid Connection
CABLE_COST_PER_METER = 1000    # 10kV Cable (Frozen soil excavation)
AVG_GRID_DISTANCE = 500        # Assumed average distance to grid access (meters) if not spatial

# Civil Engineering
CIVIL_COST_PER_PILE = 14000    # Construction + Snow shelter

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
TOTAL_EV_FLOW = 6328      # Total daily demands
# Optimization Parameters
N_DEMAND_CLUSTERS = 60
SERVICE_RADIUS_KM = 5.0
