# Repository Guidelines

## Project Structure & Module Organization
- `app.py`: Streamlit dashboard for interactive exploration and parameter tuning.
- `config.py`: global parameters (economics, technical limits) and AMAP API settings.
- `src/`: core pipeline modules (data collection, clustering, OD matrix, objectives, NSGA-II, analysis).
- `data/raw/` and `data/standardized/`: raw inputs and cleaned model inputs.
- `results/`: generated outputs (Pareto CSVs, plots, markdown reports).
- `images/`, `LWBX/`, `xinxi/`: figures and thesis drafts/supporting materials.
- `model/latex/`: LaTeX thesis project (main.tex, refs).

## Build, Test, and Development Commands
- `pip install -r requirements.txt`: install Python dependencies.
- `python check_api.py`: validate AMAP key and center location.
- `python src/data_collection.py`: pull POI data (requires AMAP key).
- `python src/data_standardization.py`: clean/cluster data and build OD matrix.
- `python src/nsga2_custom.py`: run the NSGA-II optimizer.
- `python src/analyze_results.py`: generate plots and `results/analysis_report.md`.
- `streamlit run app.py`: launch the local dashboard (`http://localhost:8501`).

## Coding Style & Naming Conventions
- Language: Python 3.8+.
- Indentation: 4 spaces; follow PEP 8 conventions where practical.
- Naming: `snake_case` for functions/vars, `SCREAMING_SNAKE_CASE` for constants (e.g., `MIN_PILES_PER_STATION`).
- Keep configuration in `config.py`; avoid hardcoding parameters inside `src/`.

## Testing Guidelines
- No automated test suite is currently configured.
- For changes, run the pipeline scripts and confirm expected files in `results/`.
- If adding tests, prefer `pytest` in a new `tests/` directory, naming files `test_*.py` and using fixed random seeds for reproducibility.

## Commit & Pull Request Guidelines
- Existing history uses short, sentence-case summaries starting with a verb (e.g., “Refine thesis content …”). Keep messages concise and descriptive.
- PRs should include: a brief summary, commands executed, and any generated artifacts (plots/CSV). Include screenshots for dashboard or visualization changes.

## Configuration & Data Notes
- `config.py` contains an AMAP API key placeholder; replace with your own and avoid committing personal keys.
- Data and results are derived artifacts; note any new input data sources or schema changes in your PR description.
