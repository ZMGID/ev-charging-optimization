# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

Graduation thesis project: a location-capacity optimization model for EV charging stations in Jilin City, China. The pipeline pulls POIs from the AMap (高德) API, clusters demand, builds an OD matrix, then runs a custom NSGA-II solver against a bi-objective model (annualized LCC vs. user time cost with M/M/c queueing). Results feed both a Streamlit dashboard and a LaTeX thesis. Many filenames, comments, and the Streamlit UI are in Chinese — preserve language when editing user-facing strings.

## Common commands

All scripts must be run from the repo root (they `sys.path.append` the project root and read paths like `data/standardized/...` relative to CWD).

```bash
pip install -r requirements.txt          # base deps; pymoo + osmnx are also used (see README) but not pinned in requirements.txt
python check_api.py                      # validate AMAP_KEY against config.CENTER_KEYWORD
python src/data_collection.py            # pull POIs (writes data/raw/, then data/processed/)
python src/data_standardization.py       # produces data/standardized/{Do_demand_table,Cj_candidate_table,Dij_od_table}.csv
python src/nsga2_custom.py               # run NSGA-II → results/pareto_solutions.csv
python src/solver.py                     # alternative entrypoint wrapping EVChargingProblem + CustomNSGA2
python src/analyze_results.py            # plots + results/analysis/ outputs + analysis_report.md
streamlit run app.py                     # interactive dashboard at http://localhost:8501
python src/generate_thesis_plots.py      # regenerate figures embedded in the LaTeX thesis
```

There is no test suite. Verify changes by re-running the relevant pipeline stage and inspecting `results/`.

## Architecture

The pipeline is strictly staged — each stage writes CSVs that the next stage reads. Skipping a stage breaks downstream code with `FileNotFoundError`.

```
AMap API ──► data/raw/ ──► data/processed/ ──► data/standardized/ ──► results/
              (collection)   (clustering,         (objectives.py        (NSGA-II,
                              od_matrix)           reads these)          analyze)
```

**Key modules:**

- `config.py` — single source of truth for **all** parameters (economic, technical, API). Never hardcode these in `src/`. Notable constants: `MIN_PILES_PER_STATION`, `MAX_PILES_PER_STATION`, `AVG_SERVICE_RATE` (μ), `TOTAL_EV_FLOW`, `N_DEMAND_CLUSTERS`, `SERVICE_RADIUS_KM`.
- `src/objectives.py` (`OptimizationModel`) — the model core. `evaluate(x, c)` returns `(Z1, Z2)` for pymoo; `evaluate_detailed(x, c)` returns a dict for analysis. **Both must keep their assignment + repair logic in sync** — `evaluate_detailed` was written to mirror `evaluate`.
- `src/queueing.py` — M/M/c `calculate_waiting_time(λ, μ, c)`. Returns `9999.0` when ρ ≥ 1 (used as an instability sentinel).
- `src/optimization_problem.py` — pymoo `ElementwiseProblem` wrapper. Decision vector is `2 * n_candidates`: first half binary x (open/closed), second half integer c (pile count, bounded by `MAX_PILES_PER_STATION`).
- `src/nsga2_custom.py` (`CustomNSGA2`) — hand-rolled NSGA-II (init/eval/sort/crowding/select/cross/mutate). It calls `problem.model.evaluate` directly when available so the **repair step inside `evaluate` mutates `decision_c` in place** — preserve this contract if refactoring.
- `src/solver.py` — convenience runner that wires `EVChargingProblem` + `CustomNSGA2` and emits `results/pareto_solutions.csv`.
- `app.py` — Streamlit dashboard. Reads `results/pareto_solutions.csv` + the three standardized CSVs and re-runs `OptimizationModel.evaluate_detailed` on user-selected solutions, so any breaking change to model inputs/outputs cascades here.

**Constraint handling.** Hard constraints are enforced two ways inside `evaluate`:
1. Heuristic repair — bumps `c` up to `max(⌊λ/μ⌋ + 1, MIN_PILES_PER_STATION)` and caps at `MAX_PILES_PER_STATION`.
2. Penalty — returns `(1e15, 1e15)` for unrecoverable violations (no stations open, x=1 with c=0, demand exceeds station capacity at max piles, or queue still unstable after repair).

The repair step **mutates the caller's `decision_c` array**; NSGA-II relies on this so post-solution capacities reflect realized configurations.

**Z1 cost model** (annualized): land + grid (transformer + cable) + equipment + civil, all multiplied by CRF; plus annual maintenance + electricity; minus annualized construction subsidy. Service-fee revenue is intentionally excluded — Z1 represents project cost from a social/government perspective. See the long comment block at the end of `evaluate` for the rationale before touching this.

**Z2 time model** (daily hours, system-wide): each demand point assigns to its closest open station; per-station wait time uses M/M/c with the post-repair `c`; energy demand assumes ~30 kWh/charge.

## Conventions

- Python 3.8+, 4-space indent, PEP 8 where practical.
- `snake_case` functions/vars, `SCREAMING_SNAKE_CASE` for `config.py` constants.
- Imports: scripts under `src/` add the project root to `sys.path` to import `config` — preserve that pattern.
- Commit messages: short sentence-case summary starting with a verb (matches existing history, e.g. "Refine thesis content …").
- The AMap key currently committed in `config.py` is the user's own — flag it but don't replace it without asking.

## Data & results

`data/raw/` and `data/processed/` are produced artifacts; `data/standardized/` is what the model actually consumes (`Do_demand_table.csv`, `Cj_candidate_table.csv`, `Dij_od_table.csv`). `results/pareto_solutions.csv` is the canonical solver output that `app.py` and `analyze_results.py` both depend on.

## Thesis (LaTeX)

`LWBX/` holds the markdown thesis draft and figures; the LaTeX project lives under `model/latex/` (per README). Compile with `xelatex → biber → xelatex → xelatex` — `ctexbook` requires xelatex.
