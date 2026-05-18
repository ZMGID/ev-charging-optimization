"""pymoo ElementwiseProblem wrapping the bi-objective model."""

import numpy as np
from pymoo.core.problem import ElementwiseProblem

from core.objectives import OptimizationModel


class EVChargingProblem(ElementwiseProblem):
    def __init__(self, model: OptimizationModel):
        self.model = model
        self.n_candidates = model.n_candidates

        n_var = 2 * self.n_candidates
        xl = np.zeros(n_var)
        xu = np.zeros(n_var)
        xu[: self.n_candidates] = 1
        xu[self.n_candidates :] = model.cfg.max_piles_per_station

        super().__init__(n_var=n_var, n_obj=2, n_ieq_constr=0, xl=xl, xu=xu)

    def _evaluate(self, x, out, *args, **kwargs):
        decision_x = x[: self.n_candidates].astype(int)
        decision_c = x[self.n_candidates :].astype(int)
        z1, z2 = self.model.evaluate(decision_x, decision_c)
        out["F"] = [z1, z2]
