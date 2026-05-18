"""FastAPI application — landing page + new-run form + progress polling."""

from __future__ import annotations

import os
from pathlib import Path

# Load .env (AMAP_KEY etc.) before any service module reads it.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.services import demo, jobs, viewer
from app.services import settings as user_settings
from app.services.jobs import JOB_STORE, start_job
from core.config import RunConfig, jilin_default

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(title="EV Charging Station Optimizer",
              description="基于 NSGA-II 的电动汽车充电站选址-容量协同优化系统")

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


# ---------------------------------------------------------------------------
# Index — landing with bundled Jilin demo
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    artefacts = demo.ensure_demo_rendered()
    cfg = artefacts["config"]
    return templates.TemplateResponse("index.html", {
        "request": request,
        "run_id": cfg.run_id,
        "city_name": cfg.city_name,
        "demo_pareto_url": f"/file/{cfg.run_id}/figures/pareto_front.png",
        "demo_layout_url": f"/file/{cfg.run_id}/figures/solution_c_layout.png",
        "config": cfg.to_dict(),
        "amap_key_set": bool(user_settings.get_effective_amap_key()),
    })


# ---------------------------------------------------------------------------
# JSON API for the interactive viewer
# ---------------------------------------------------------------------------
@app.get("/api/runs/{run_id}/solutions")
def api_solutions(run_id: str):
    try:
        data = viewer.list_solutions(run_id)
    except FileNotFoundError:
        raise HTTPException(404, "Run results not found.")
    return JSONResponse(data)


@app.get("/api/runs/{run_id}/solution/{sol_idx}")
def api_solution_detail(run_id: str, sol_idx: int):
    try:
        data = viewer.solution_detail(run_id, sol_idx)
    except FileNotFoundError:
        raise HTTPException(404, "Run results not found.")
    if data is None:
        raise HTTPException(404, "Solution not found or infeasible.")
    return JSONResponse(data)


@app.get("/view/{run_id}", response_class=HTMLResponse)
def view_run(request: Request, run_id: str):
    cfg = viewer.resolve_run_config(run_id)
    pareto_csv = os.path.join(cfg.results_dir, "pareto_solutions.csv")
    if not os.path.exists(pareto_csv):
        raise HTTPException(404, f"Run {run_id} has no results yet.")
    return templates.TemplateResponse("index.html", {
        "request": request,
        "run_id": run_id,
        "city_name": cfg.city_name,
        "demo_pareto_url": f"/file/{run_id}/figures/pareto_front.png",
        "demo_layout_url": f"/file/{run_id}/figures/solution_c_layout.png",
        "config": cfg.to_dict(),
        "amap_key_set": bool(user_settings.get_effective_amap_key()),
        "is_custom_run": run_id != demo.DEMO_RUN_ID,
    })


# ---------------------------------------------------------------------------
# New-run form
# ---------------------------------------------------------------------------
@app.get("/run/new", response_class=HTMLResponse)
def new_run_form(request: Request):
    defaults = jilin_default().to_dict()
    return templates.TemplateResponse("new_run.html", {
        "request": request,
        "defaults": defaults,
        "amap_key_set": bool(user_settings.get_effective_amap_key()),
    })


@app.post("/run/new")
async def submit_new_run(request: Request):
    """Build a RunConfig from the form and start the pipeline.

    Only city/center/coords/side are required; everything else falls back
    to the thesis defaults defined on RunConfig. After we apply the user's
    side length we auto-derive the grid / clusters / radius geometry,
    and recompute the daily charging demand from the supplied multipliers
    so the user's α / κ_u / P_c choices actually flow through.
    """
    form = await request.form()

    def _f(name, cast, default):
        v = form.get(name)
        if v is None or v == "":
            return default
        try:
            return cast(v)
        except (ValueError, TypeError):
            return default

    cfg = RunConfig()
    # --- Required identity ---
    cfg.city_name = (form.get("city_name") or cfg.city_name).strip()
    cfg.center_keyword = (form.get("center_keyword") or cfg.center_keyword).strip()
    cfg.center_location = (form.get("center_location") or cfg.center_location).strip()

    # --- Auto-derive everything geometric from the side length ---
    side = _f("study_area_side_km", float, cfg.study_area_side_km)
    cfg.derive_from_side(side)

    # --- Demand factors ---
    cfg.city_vehicles_wan = _f("city_vehicles_wan", float, cfg.city_vehicles_wan)
    cfg.province_vehicles_wan = _f("province_vehicles_wan", float, cfg.province_vehicles_wan)
    cfg.province_ev_wan = _f("province_ev_wan", float, cfg.province_ev_wan)
    cfg.cold_adjustment_alpha = _f("cold_adjustment_alpha", float, cfg.cold_adjustment_alpha)
    cfg.urbanization_ratio_kappa = _f("urbanization_ratio_kappa", float, cfg.urbanization_ratio_kappa)
    cfg.daily_charge_prob = _f("daily_charge_prob", float, cfg.daily_charge_prob)
    cfg.recompute_demand()

    # --- Economic overrides ---
    cfg.discount_rate = _f("discount_rate", float, cfg.discount_rate)
    cfg.project_years = _f("project_years", int, cfg.project_years)
    cfg.land_cost_per_m2 = _f("land_cost_per_m2", float, cfg.land_cost_per_m2)
    cfg.land_area_per_pile = _f("land_area_per_pile", float, cfg.land_area_per_pile)
    cfg.charger_cost_per_pile = _f("charger_cost_per_pile", float, cfg.charger_cost_per_pile)
    cfg.hv_package_per_station = _f("hv_package_per_station", float, cfg.hv_package_per_station)
    cfg.cable_cost_per_meter = _f("cable_cost_per_meter", float, cfg.cable_cost_per_meter)
    cfg.avg_grid_distance_m = _f("avg_grid_distance_m", float, cfg.avg_grid_distance_m)
    cfg.civil_cost_per_pile = _f("civil_cost_per_pile", float, cfg.civil_cost_per_pile)
    cfg.maintenance_rate = _f("maintenance_rate", float, cfg.maintenance_rate)
    cfg.subsidy_per_kw = _f("subsidy_per_kw", float, cfg.subsidy_per_kw)
    cfg.avg_power_per_pile_kw = _f("avg_power_per_pile_kw", float, cfg.avg_power_per_pile_kw)

    # --- Queueing overrides ---
    cfg.avg_service_rate = _f("avg_service_rate", float, cfg.avg_service_rate)
    cfg.max_wait_minutes = _f("max_wait_minutes", int, cfg.max_wait_minutes)
    cfg.min_piles_per_station = _f("min_piles_per_station", int, cfg.min_piles_per_station)
    cfg.max_piles_per_station = _f("max_piles_per_station", int, cfg.max_piles_per_station)

    # --- NSGA-II overrides ---
    cfg.pop_size = _f("pop_size", int, cfg.pop_size)
    cfg.n_gen = _f("n_gen", int, cfg.n_gen)
    cfg.seed = _f("seed", int, cfg.seed)

    # --- POI keywords ---
    cfg.demand_keywords = form.get("demand_keywords") or cfg.demand_keywords
    cfg.candidate_keywords = form.get("candidate_keywords") or cfg.candidate_keywords

    st = start_job(cfg)
    return RedirectResponse(url=f"/run/{st.job_id}", status_code=303)


# ---------------------------------------------------------------------------
# Progress page + HTMX partial
# ---------------------------------------------------------------------------
@app.get("/run/{job_id}", response_class=HTMLResponse)
def run_status(request: Request, job_id: str):
    st = JOB_STORE.get(job_id)
    if not st:
        raise HTTPException(404, "Job not found.")
    return templates.TemplateResponse("run.html", {"request": request, "state": st.to_view()})


@app.get("/run/{job_id}/partial", response_class=HTMLResponse)
def run_status_partial(request: Request, job_id: str):
    st = JOB_STORE.get(job_id)
    if not st:
        raise HTTPException(404, "Job not found.")
    template = "_run_done.html" if st.done else "_run_progress.html"
    return templates.TemplateResponse(template, {
        "request": request,
        "state": st.to_view(),
        "file_sections": jobs.list_run_files(job_id),
    })


# ---------------------------------------------------------------------------
# File serving — figures + CSVs from the run output directories
# ---------------------------------------------------------------------------
@app.get("/file/{run_id}/{kind}/{name}")
def serve_run_file(run_id: str, kind: str, name: str):
    allowed_kinds = {"figures", "results", "standardized", "processed"}
    if kind not in allowed_kinds:
        raise HTTPException(400, "Unknown file kind.")
    safe = "".join(c for c in name if c.isalnum() or c in "._-")
    path = Path("runs") / run_id / kind / safe
    if not path.exists():
        raise HTTPException(404, f"{path} not found.")
    return FileResponse(str(path))


# ---------------------------------------------------------------------------
# Settings — AMap key override
# ---------------------------------------------------------------------------
@app.get("/settings", response_class=HTMLResponse)
def settings_get(request: Request, saved: bool = False):
    return templates.TemplateResponse("settings.html", {
        "request": request,
        "current_key": user_settings.get_effective_amap_key(),
        "user_key": user_settings.get_user_amap_key(),
        "env_key_present": bool(os.getenv("AMAP_KEY")),
        "saved": saved,
    })


@app.post("/settings")
async def settings_post(request: Request):
    form = await request.form()
    user_settings.set_user_amap_key(form.get("amap_key") or "")
    return RedirectResponse(url="/settings?saved=1", status_code=303)


@app.get("/health")
def health():
    return {"status": "ok"}
