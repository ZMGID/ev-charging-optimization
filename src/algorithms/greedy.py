"""贪心启发式（对照算法）。

策略（需求优先 + 最少桩）：
1. 按需求点 λ 从高到低排序
2. 对每个需求点 i：若 i 还未被覆盖（最近开放站距离 > R）则在 i 的 R 范围内找最近未开候选站 j，开它
3. 各开放站按分配到的总 λ 配桩：c_j = max(⌊λ_j/μ⌋+1, MIN_PILES)

返回单个解（不是 Pareto 集），其 Z1/Z2 由 OptimizationModel.evaluate 计算。
"""
import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def greedy_solve(model, coverage_km=5.0):
    """对一个 OptimizationModel 实例运行贪心启发式，返回 (x, c, z1, z2)。"""
    n_d = model.n_demands
    n_c = model.n_candidates
    mu = model.mu

    x = np.zeros(n_c, dtype=int)
    # 需求点按 λ 降序
    order = np.argsort(-model.lambdas)

    for i in order:
        d_vec = model.dist_matrix[i, :]
        # 是否已被某个开放站覆盖
        open_idx = np.where(x == 1)[0]
        if len(open_idx) > 0 and d_vec[open_idx].min() <= coverage_km:
            continue
        # 选最近未开候选站
        unopened = np.where(x == 0)[0]
        if len(unopened) == 0:
            break
        j_star = unopened[np.argmin(d_vec[unopened])]
        x[j_star] = 1

    # 兜底：若仍有需求点未被覆盖，强制把它最近的候选站开起来
    open_idx = np.where(x == 1)[0]
    for i in range(n_d):
        if x.sum() == 0 or model.dist_matrix[i, open_idx].min() > 1e8:
            # 找全局最近
            j_star = np.argmin(model.dist_matrix[i, :])
            x[j_star] = 1
            open_idx = np.where(x == 1)[0]

    # 按需求分配计算每站负载
    open_idx = np.where(x == 1)[0]
    station_demand = {j: 0.0 for j in open_idx}
    for i in range(n_d):
        d_open = model.dist_matrix[i, open_idx]
        closest = open_idx[np.argmin(d_open)]
        station_demand[closest] += model.lambdas[i]

    # 配桩
    c = np.zeros(n_c, dtype=int)
    min_piles = config.MIN_PILES_PER_STATION
    max_piles = config.MAX_PILES_PER_STATION
    for j, lam in station_demand.items():
        c_stab = int(np.floor(lam / mu)) + 1
        c[j] = int(min(max(c_stab, min_piles), max_piles))

    z1, z2 = model.evaluate(x.copy(), c.copy())
    return x, c, z1, z2
