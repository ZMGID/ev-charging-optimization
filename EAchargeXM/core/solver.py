"""Solver entrypoint — wires the problem + NSGA-II and writes pareto CSV."""

from __future__ import annotations

import os
import random
from typing import Callable, Optional

import numpy as np
import pandas as pd

from core.algorithms.nsga2 import CustomNSGA2
from core.algorithms.problem import EVChargingProblem
from core.config import RunConfig
from core.objectives import OptimizationModel


def solve(run_config: RunConfig,
          progress_cb: Optional[Callable[[int, int, float], None]] = None) -> str:
    """Run NSGA-II for one configuration. Returns the pareto CSV path."""
    random.seed(run_config.seed)
    np.random.seed(run_config.seed)

    model = OptimizationModel(run_config)
    problem = EVChargingProblem(model)
    algorithm = CustomNSGA2(problem,
                            pop_size=run_config.pop_size,
                            n_gen=run_config.n_gen,
                            progress_cb=progress_cb)
    final_pop = algorithm.solve()
    pareto_front = [ind for ind in final_pop if ind.rank == 0]
    if not pareto_front:
        raise RuntimeError("NSGA-II returned an empty Pareto front.")

    rows = []
    for ind in pareto_front:
        row = {"Z1_Cost_RMB": ind.objectives[0], "Z2_Time_Hours": ind.objectives[1]}
        for i, v in enumerate(ind.x):
            row[f"x_{i}"] = v
        for i, v in enumerate(ind.c):
            row[f"c_{i}"] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(run_config.results_dir, exist_ok=True)
    out_path = os.path.join(run_config.results_dir, "pareto_solutions.csv")
    df.to_csv(out_path, index=False)
    return out_path
