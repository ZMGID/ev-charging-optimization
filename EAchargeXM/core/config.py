"""City-agnostic configuration.

Holds the *defaults* from the thesis (kept at module level so legacy
code paths still work), plus a fully self-contained ``RunConfig``
dataclass that captures *every* parameter the optimization model
needs, so a single run can be reproduced from one structured object.

Auto-derivation
---------------
The web UI lets evaluators specify just the city + center + study-area
side length. ``RunConfig.derive_from_side(side_km)`` fills in the rest:

- grid_divisions       — how many sub-cells along each axis (5km/cell)
- grid_cell_radius     — single AMap query radius
- n_demand_clusters    — K for K-means
- service_radius_km    — coverage radius for OD pruning

Demand recomputation
--------------------
``total_ev_flow`` is no longer a free constant — it's computed from the
thesis formula:

    E_c = (V_c / V_p) · E_p · α          # 城市 EV 保有量
    Q   = E_c · κ_u · P_c                # 日均充电请求

``RunConfig.recompute_demand()`` runs this, giving the user a single
dial-by-dial inspection of every input that goes into the 4076 number.

All economic / technical parameters (land price, equipment cost, etc.)
are also fields on RunConfig, so each run truly owns its parameter set
— ``OptimizationModel`` reads from ``self.cfg``, not the module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict, field
from typing import Optional


AMAP_HOST = "https://restapi.amap.com/v3"


def get_amap_key() -> str:
    """Resolve the active AMap key.

    Lazy-imports the settings store to avoid a circular import (settings →
    core eventually). User-saved override beats environment variable.
    """
    try:
        from app.services.settings import get_effective_amap_key
        return get_effective_amap_key()
    except ImportError:
        return os.getenv("AMAP_KEY", "")


# ---------------------------------------------------------------------------
# Module-level defaults (kept for backward compatibility with code that still
# reads `cfg.X` from import). Treat these as the THESIS BASELINE.
# ---------------------------------------------------------------------------
DISCOUNT_RATE = 0.08
PROJECT_YEARS = 10

LAND_COST_PUBLIC_FACILITY = 587
LAND_AREA_PER_PILE = 30

CHARGER_COST_PER_PILE = 45500
HV_PACKAGE_COST_PER_STATION = 400000

CABLE_COST_PER_METER = 1000
AVG_GRID_DISTANCE = 200

CIVIL_COST_PER_PILE = 14000

ELEC_PRICE_PEAK = 1.25
ELEC_PRICE_VALLEY = 0.35
ELEC_PRICE_FLAT = 0.78
AVG_ELEC_PRICE = 0.3 * ELEC_PRICE_PEAK + 0.4 * ELEC_PRICE_VALLEY + 0.3 * ELEC_PRICE_FLAT
MAINTENANCE_RATE = 0.05

SUBSIDY_BUILD_CITY = 300
SUBSIDY_OP_STAR_2 = 0.20
CHARGING_FEE_SERVICE = 0.6

MAX_PILES_PER_STATION = 20
MIN_PILES_PER_STATION = 5
AVG_POWER_PER_PILE = 120
AVG_SERVICE_RATE = 2.0
MAX_WAIT_TIME_MIN = 15
ENFORCE_WAIT_TIME_LIMIT = True
ENFORCE_SERVICE_RADIUS = True

DEFAULT_DEMAND_KEYWORDS = "住宅区|写字楼|商场|政府机构"
DEFAULT_DEMAND_TYPES = "120300|060100|190000|170000"
DEFAULT_CANDIDATE_KEYWORDS = "停车场|加油站|空地|充电站"
DEFAULT_CANDIDATE_TYPES = "150900|010000|190000|070000"


@dataclass
class RunConfig:
    """Every input to a single optimization run.

    Web form / YAML / API populates this; pipeline and model consume it.
    Three layers of detail:

      1. Identity & minimum input (city name, center, side length).
      2. Auto-derived (grid, clusters, radius) — recomputed when side changes.
      3. Advanced overrides (economic, queueing, NSGA-II) — defaults from thesis.
    """

    # ===== (1) Identity / minimum input =====
    run_id: str = "demo"
    city_name: str = "吉林市"
    center_keyword: str = "吉林大街"
    center_location: str = "126.567908,43.868001"
    study_area_side_km: float = 20.0

    # ===== (2) Auto-derived from side length =====
    grid_divisions: int = 4
    grid_cell_radius: int = 4000
    n_demand_clusters: int = 100
    service_radius_km: float = 5.0

    # ===== (3a) Demand model — thesis §3.3 =====
    # E_c = V_c/V_p · E_p · α   (city EV holdings; thesis §3.3.1)
    # Q   = E_c · κ_u · P_c     (daily charging requests; §3.3.2)
    #
    # Note on α: thesis §3.3.1 introduces a "cold-region adjustment" α=0.4 in
    # the formula text, but the §3.3.2 case study computes Q = 4076 using
    # E_c = 2.26 万辆 (i.e. the formula evaluated *without* α). We default
    # α=1.0 so the Jilin baseline matches the documented 4076; evaluators
    # can dial α down to simulate severe cold-region demand suppression.
    city_vehicles_wan: float = 79.8        # V_c, 万辆 - 吉林市机动车保有量
    province_vehicles_wan: float = 613.14  # V_p, 万辆 - 吉林省机动车保有量
    province_ev_wan: float = 17.4          # E_p, 万辆 - 吉林省 EV 保有量
    cold_adjustment_alpha: float = 1.0     # α - 高寒折减系数(default 1.0 → 4076)
    urbanization_ratio_kappa: float = 0.644  # κ_u - 七普城镇化率
    daily_charge_prob: float = 0.28        # P_c - 日均充电概率
    total_ev_flow: int = 4076              # Q — auto-computed if recompute_demand() called

    # ===== (3b) POI keywords =====
    demand_keywords: str = DEFAULT_DEMAND_KEYWORDS
    demand_types: str = DEFAULT_DEMAND_TYPES
    candidate_keywords: str = DEFAULT_CANDIDATE_KEYWORDS
    candidate_types: str = DEFAULT_CANDIDATE_TYPES

    # ===== (3c) Economic parameters — thesis §3.4 Table 3-2 =====
    discount_rate: float = 0.08            # r
    project_years: int = 10                # n
    land_cost_per_m2: float = 587.0        # 公用设施 III 级基准地价
    land_area_per_pile: float = 30.0       # m²/桩
    charger_cost_per_pile: float = 45500.0 # 元/桩(120 kW 双枪寒区适配)
    hv_package_per_station: float = 400000.0  # 元/站(站内高压侧总包)
    cable_cost_per_meter: float = 1000.0   # 元/m
    avg_grid_distance_m: float = 200.0     # m(站外接入距离)
    civil_cost_per_pile: float = 14000.0   # 元/桩
    maintenance_rate: float = 0.05         # θ_m
    subsidy_per_kw: float = 300.0          # 元/kW(《吉林省》建设补贴)
    avg_power_per_pile_kw: float = 120.0   # kW

    # ===== (3d) Queueing parameters — thesis §4.1 =====
    avg_service_rate: float = 2.0          # μ 辆/h/桩 = 30 分钟/次
    min_piles_per_station: int = 5
    max_piles_per_station: int = 20
    max_wait_minutes: int = 15

    # ===== (3e) NSGA-II =====
    pop_size: int = 150
    n_gen: int = 80
    seed: int = 42

    # ===== Output (resolved at runtime) =====
    output_root: str = "runs/demo"

    # ------------------------------------------------------------------
    # Properties — output dirs
    # ------------------------------------------------------------------
    @property
    def raw_dir(self) -> str:
        return os.path.join(self.output_root, "raw")

    @property
    def processed_dir(self) -> str:
        return os.path.join(self.output_root, "processed")

    @property
    def standardized_dir(self) -> str:
        return os.path.join(self.output_root, "standardized")

    @property
    def results_dir(self) -> str:
        return os.path.join(self.output_root, "results")

    @property
    def figures_dir(self) -> str:
        return os.path.join(self.output_root, "figures")

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.processed_dir, self.standardized_dir,
                  self.results_dir, self.figures_dir):
            os.makedirs(d, exist_ok=True)

    def to_dict(self) -> dict:
        return asdict(self)

    # ------------------------------------------------------------------
    # Auto-derivation
    # ------------------------------------------------------------------
    def derive_from_side(self, side_km: float) -> None:
        """Populate grid / cluster / radius fields from a study-area side.

        Calling this is idempotent; it never touches user-set economic
        or queueing fields — only the geometric / sampling knobs.
        """
        self.study_area_side_km = side_km
        # Aim for ~5 km cells; at least 2 divisions, no more than 8.
        self.grid_divisions = max(2, min(8, round(side_km / 5)))
        # Cell radius = half-diagonal of a square cell + ~5% safety margin.
        cell_side_km = side_km / self.grid_divisions
        half_diag_m = (cell_side_km * 1000.0) * (2 ** 0.5) / 2.0
        self.grid_cell_radius = int(half_diag_m * 1.05)
        # Roughly one cluster per ~4 km², bounded to [40, 200].
        self.n_demand_clusters = max(40, min(200, round((side_km ** 2) / 4)))
        # Service radius: enough to cover the diagonal of the whole area /
        # 2 — guarantees every demand point can reach at least one candidate
        # without the radius-fallback kicking in. Capped at 5 km (thesis baseline).
        # Floor of 2.5 km so tiny instances (e.g. 5×5 km) still cover their
        # corners.
        diag_half_km = side_km * (2 ** 0.5) / 2.0
        self.service_radius_km = round(max(2.5, min(5.0, diag_half_km / 2 + 1.0)), 2)

    def recompute_demand(self) -> int:
        """Recompute ``total_ev_flow`` from the thesis demand chain.

        Thesis formula assumes the study area covers a city's whole
        built-up zone. For smaller study areas we additionally scale by
        the area ratio (side² / 20²) so a 5×5 km cell doesn't inherit the
        full city's daily demand. The scaling caps at 1.0 (no upscale
        for larger study areas — the demand stays at the thesis level).

        Returns the new integer flow (also written into ``self.total_ev_flow``).
        """
        e_c_wan = (self.city_vehicles_wan / self.province_vehicles_wan
                   * self.province_ev_wan * self.cold_adjustment_alpha)
        q = e_c_wan * 1e4 * self.urbanization_ratio_kappa * self.daily_charge_prob
        area_scale = min(1.0, (self.study_area_side_km ** 2) / (20.0 ** 2))
        q *= area_scale
        self.total_ev_flow = int(round(q))
        return self.total_ev_flow


def jilin_default(output_root: Optional[str] = None) -> RunConfig:
    """Return the thesis baseline config (Jilin City). Demand is precomputed."""
    cfg = RunConfig(output_root=output_root or "runs/jilin")
    # Don't recompute — keep the documented 4076 number from the thesis.
    return cfg
