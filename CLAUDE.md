# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

Graduation thesis project: a location-capacity optimization model for EV charging stations in Jilin City, China. The pipeline pulls POIs from the AMap (高德) API, clusters demand, builds an OD matrix, then runs a custom NSGA-II solver against a bi-objective model — **annualized LCC ($Z_1$, project-cost perspective; one-time net investment is the user-facing dual of this) vs. user time cost ($Z_2$) with M/M/c queueing**. Results feed both a Streamlit dashboard and a markdown thesis. Many filenames, comments, and the Streamlit UI are in Chinese — preserve language when editing user-facing strings.

## Common commands

All scripts must be run from the repo root (they `sys.path.append` the project root and read paths like `data/standardized/...` relative to CWD).

```bash
# Install — requirements.txt is incomplete; pymoo/seaborn/folium/streamlit-folium are imported but not pinned
pip install -r requirements.txt
pip install pymoo seaborn folium streamlit-folium

python check_api.py                      # validate AMAP_KEY against config.CENTER_KEYWORD
python src/data_collection.py            # pull POIs (writes data/raw/, then data/processed/)
python src/data_standardization.py       # produces data/standardized/{Do_demand_table,Cj_candidate_table,Dij_od_table}.csv
python src/solver.py                     # run NSGA-II → results/pareto_solutions.csv  (canonical entrypoint)
python src/analyze_results.py            # plots + results/analysis/ outputs
streamlit run app.py                     # interactive dashboard at http://localhost:8501
python src/generate_thesis_plots.py      # regenerate figures embedded in the thesis
```

`src/nsga2_custom.py` has no `__main__` — always go through `src/solver.py`. There is no test suite; verify changes by re-running the relevant pipeline stage and inspecting `results/`.

If the venv is broken (Homebrew Python upgrade leaves `.venv/bin/python` as a broken symlink), `rm -rf .venv && python3 -m venv .venv` and reinstall.

## Architecture

The pipeline is strictly staged — each stage writes CSVs that the next stage reads. Skipping a stage breaks downstream code with `FileNotFoundError`.

```
AMap API ──► data/raw/ ──► data/processed/ ──► data/standardized/ ──► results/
              (collection)   (clustering,         (objectives.py        (NSGA-II,
                              od_matrix)           reads these)          analyze, app)
```

**Key modules:**

- `config.py` — single source of truth for **all** parameters (economic, technical, API). Never hardcode these in `src/`. Notable constants: `LAND_COST_PUBLIC_FACILITY` (587 元/m², 工矿仓储 III 级), `LAND_AREA_PER_PILE` (30 m²), `HV_PACKAGE_COST_PER_STATION` (400 000 元/站, 站内高压侧总包), `AVG_GRID_DISTANCE` (200 m), `CHARGER_COST_PER_PILE` (45 500 元/桩), `MIN_PILES_PER_STATION` (5), `MAX_PILES_PER_STATION` (20), `AVG_SERVICE_RATE` μ (2/h/桩), `TOTAL_EV_FLOW` (6328 次/天).
- `src/objectives.py` (`OptimizationModel`) — model core.
  - `evaluate(x, c)` → `(Z1, Z2)` for pymoo. Mutates `c` in place via the repair step.
  - `evaluate_detailed(x, c)` → dict for analysis & dashboard. Returns time metrics PLUS a one-time CAPEX breakdown: `capex_land`, `capex_grid`, `capex_equip`, `capex_civil`, `capex_total`, `subsidy_total`, `capex_net`, `opex_maint_annual`, `repaired_c`. **Both functions must keep their assignment + repair logic in sync.**
- `src/queueing.py` — M/M/c `calculate_waiting_time(λ, μ, c)`. Returns `9999.0` when ρ ≥ 1 (instability sentinel).
- `src/optimization_problem.py` — pymoo `ElementwiseProblem` wrapper. Decision vector is `2 * n_candidates`: first half binary x (open/closed), second half integer c (pile count, bounded by `MAX_PILES_PER_STATION`).
- `src/nsga2_custom.py` (`CustomNSGA2`) — hand-rolled NSGA-II (init/eval/sort/crowding/select/cross/mutate). Calls `problem.model.evaluate` directly when available so the **repair step inside `evaluate` mutates `decision_c` in place** — preserve this contract if refactoring.
- `src/solver.py` — wires `EVChargingProblem` + `CustomNSGA2`, emits `results/pareto_solutions.csv`. **Canonical run entrypoint.**
- `app.py` — Streamlit dashboard. Reads `results/pareto_solutions.csv` + the three standardized CSVs, then in `enrich_with_capex` re-runs `evaluate_detailed` on every Pareto solution to derive `Capex_Net_Wan`/`Capex_Total_Wan`/`Capex_Subsidy_Wan`/`Opex_Maint_Wan_Yr` columns. The slider, dropdown, Pareto axis, and primary KPI all show **一次性净投资 (万元)**; annualized $Z_1$ is shown only as a secondary "等效年化成本" metric. Any breaking change to `evaluate_detailed`'s return dict will cascade here.

**Constraint handling.** Hard constraints are enforced two ways inside `evaluate`:
1. Heuristic repair — bumps `c` up to `max(⌊λ/μ⌋ + 1, MIN_PILES_PER_STATION)` and caps at `MAX_PILES_PER_STATION`.
2. Penalty `(1e15, 1e15)` — for unrecoverable violations (no stations open, demand exceeds station capacity at max piles, queue still unstable after repair).

The repair step **mutates the caller's `decision_c` array**; NSGA-II relies on this so post-solution capacities reflect realized configurations.

**Z1 cost model** — Note this was rewritten and the old comments are misleading. Current formula:
```
Z1 = Σ_j x_j · [(C_g + c_j(C_e + C_v + a·C_l) − S_j) · γ  +  c_j · C_e · θ_m]
```
- 站级固定 $C_g$ = `HV_PACKAGE_COST_PER_STATION` + `AVG_GRID_DISTANCE × CABLE_COST_PER_METER`
- 桩级线性项 = 设备 + 土建 + 单桩占地 × 公用设施用地基准价
- 补贴 $S_j = \min(c_j \cdot 120 \cdot 300,\ 0.5 \cdot c_j \cdot C_e)$
- 维护 $\theta_m = 5\%$ 设备价
- $\gamma$ ≈ 0.149 (r=8%, n=10)

**Electricity is intentionally NOT in $Z_1$** — user-paid electricity is pass-through (revenue ↔ expense cancel) and the project-cost perspective excludes it. Two earlier bugs are now fixed: (1) CAPEX/OPEX accumulator was double-counted across pre- and post-repair loops; (2) $Z_1$ used to add `elec_cost_annual` without subtracting matching service-fee revenue, inflating cost ~85%. Don't reintroduce either.

**Z2 time model** (daily hours, system-wide): each demand point assigns to its closest open station; per-station wait time uses M/M/c with the post-repair `c`; energy demand assumes ~30 kWh/charge.

## Conventions

- Python 3.8+, 4-space indent, PEP 8 where practical.
- `snake_case` functions/vars, `SCREAMING_SNAKE_CASE` for `config.py` constants.
- Imports: scripts under `src/` add the project root to `sys.path` to import `config` — preserve that pattern.
- Commit messages: short sentence-case summary starting with a verb (matches existing history, e.g. "Recalibrate Z1 cost model …").
- The AMap key currently committed in `config.py` is the user's own — flag it but don't replace it without asking.

## Data & results

`data/raw/` and `data/processed/` are produced artifacts; `data/standardized/` is what the model actually consumes (`Do_demand_table.csv`, `Cj_candidate_table.csv`, `Dij_od_table.csv`). `results/pareto_solutions.csv` is the canonical solver output that `app.py` and `analyze_results.py` both depend on. `results/analysis/pareto_front.png` is the Pareto plot — when you regenerate it, also copy to `LWBX/images/pareto_front.png` (the thesis references the latter).

After any `config.py` change that touches the per-station fixed cost, you **must** rerun `python src/data_standardization.py` because the candidate CSV bakes `fixed_cost`/`charger_cost` columns from those constants.

## Thesis

`LWBX/面向"碳中和"…研究.md` is the **single source of truth** for the thesis (after the recent docx-as-source-of-truth migration). `LWBX/论文word.docx` is a historical artifact, untracked; do not edit it. To regenerate a docx for submission, use `pandoc 'LWBX/面向…md' -o 论文.docx --resource-path=LWBX`. All thesis figures live in `LWBX/images/` (image1-9.png are docx-extracted, plus `pareto_front.png` which is freshly generated by `src/analyze_results.py`).

When the model changes, the parts of the thesis that need updating are: §3.4 Table 3-2 (parameter values), §4.2.2 Z1 formula, §5.1 Pareto-front intervals, Table 5-1 (three-scheme comparison), §5.2.1-3 narrative numbers, and the conclusion. The abstract states the headline edge: scheme C beats the cost-priority baseline by **+24% one-time net investment → -87% system time** — keep this consistent if reruns shift it.
