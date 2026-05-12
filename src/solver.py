import numpy as np
import pandas as pd
import random
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.optimization_problem import EVChargingProblem
from src.nsga2_custom import CustomNSGA2


def solve(seed=42):
    # 固定 NSGA-II 的随机源,保证敏感性分析可复现
    random.seed(seed)
    np.random.seed(seed)

    print(f"Initializing Optimization Problem... (seed={seed})")
    problem = EVChargingProblem()
    print(f"Problem defined: {problem.n_candidates} candidates -> {problem.n_var} variables.")
    
    # 决策向量为 2*M(M=候选点数)。M≈200 时,种群与代数适当上调以维持搜索密度。
    print("Configuring Custom NSGA-II Algorithm...")
    algorithm = CustomNSGA2(problem, pop_size=150, n_gen=80)
    
    # Run
    final_pop = algorithm.solve()
    
    # Process Results (Filter only Rank 0, which is the first front)
    pareto_front = [ind for ind in final_pop if ind.rank == 0]
    
    if pareto_front:
        print(f"Found {len(pareto_front)} Pareto optimal solutions.")
        
        data = []
        for ind in pareto_front:
            row = {
                'Z1_Cost_RMB': ind.objectives[0],
                'Z2_Time_Hours': ind.objectives[1]
            }
            # Add variables
            for i, val in enumerate(ind.x):
                row[f'x_{i}'] = val
            for i, val in enumerate(ind.c):
                row[f'c_{i}'] = val
            data.append(row)
            
        df_result = pd.DataFrame(data)
        
        os.makedirs('results', exist_ok=True)
        out_path = 'results/pareto_solutions.csv'
        df_result.to_csv(out_path, index=False)
        print(f"Saved Pareto solutions to {out_path}")
        
    else:
        print("No solution found!")

if __name__ == "__main__":
    solve()

