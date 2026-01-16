import numpy as np
from pymoo.core.problem import ElementwiseProblem
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.objectives import OptimizationModel

class EVChargingProblem(ElementwiseProblem):
    def __init__(self):
        self.model = OptimizationModel()
        self.n_candidates = self.model.n_candidates
        
        # Decision Variables:
        # 1. Location x (Binary): n_candidates variables [0, 1]
        # 2. Capacity c (Integer): n_candidates variables [0, MAX_PILES]
        # Total vars = 2 * n_candidates
        
        n_var = 2 * self.n_candidates
        
        # Lower bounds
        xl = np.zeros(n_var)
        
        # Upper bounds
        xu = np.zeros(n_var)
        xu[:self.n_candidates] = 1 # Binary x
        xu[self.n_candidates:] = config.MAX_PILES_PER_STATION # Integer c
        
        # Note: Lower bound for c is 0. 
        # Constraint: If x=1, c >= MIN_PILES. This is handled by repair/penalty.
        
        super().__init__(n_var=n_var, 
                         n_obj=2, 
                         n_ieq_constr=0, # Constraints handled via penalty in obj
                         xl=xl, 
                         xu=xu)
        
    def _evaluate(self, x, out, *args, **kwargs):
        # Split decision vector
        # x_dec: Binary [0..M-1]
        # c_dec: Integer [M..2M-1]
        
        decision_x = x[:self.n_candidates].astype(int)
        decision_c = x[self.n_candidates:].astype(int)
        
        # Repair logic (Optional but good for heuristic speedup)
        # If x=0, force c=0 (cost is handled in evaluate, but this cleans the gene)
        # If x=1, ensure c>=1 (handled in evaluate via penalty if c=0)
        
        # Call model
        z1, z2 = self.model.evaluate(decision_x, decision_c)
        
        out["F"] = [z1, z2]
