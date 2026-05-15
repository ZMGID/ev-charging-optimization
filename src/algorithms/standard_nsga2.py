"""标准 NSGA-II（对照算法）。

去掉改进版中的所有"一致性修复"逻辑——初始化和变异都不再强制 x=0→c=0、c≥MIN_PILES。
约束违反完全由 OptimizationModel 中 `repair_enabled=False` 的惩罚函数承担。
"""
import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.nsga2_custom import CustomNSGA2, Individual


class StandardNSGA2(CustomNSGA2):
    """标准 NSGA-II：纯随机初始化 + 纯变异，无修复算子。"""

    def initialize_population(self):
        pop = []
        max_piles = int(self.problem.xu[self.problem.n_candidates])
        for _ in range(self.pop_size):
            x = np.random.randint(0, 2, self.problem.n_candidates)
            c = np.random.randint(0, max_piles + 1, self.problem.n_candidates)
            # 不做一致性修复
            ind = Individual(x, c)
            self.evaluate(ind)
            pop.append(ind)
        return pop

    def mutation(self, ind):
        # 位翻转 x
        x_mut_mask = np.random.rand(len(ind.x)) < (1.0 / len(ind.x))
        ind.x[x_mut_mask] = 1 - ind.x[x_mut_mask]

        # 随机步进 c
        max_piles = int(self.problem.xu[self.problem.n_candidates])
        c_mut_mask = np.random.rand(len(ind.c)) < (1.0 / len(ind.c))
        noise = np.random.randint(-2, 3, size=len(ind.c))
        ind.c[c_mut_mask] += noise[c_mut_mask]
        ind.c = np.clip(ind.c, 0, max_piles)
        # 不做一致性修复
