"""HV（超体积）和 IGD（反世代距离）指标计算。

使用 pymoo.indicators。注意 pymoo 的 HV/IGD 都假定"越小越好"的最小化问题，
本项目的 Z1/Z2 正好都是最小化目标。
"""
import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD


def non_dominated_filter(points):
    """对一组 (Z1, Z2) 点做非支配过滤，返回 Pareto 前沿。

    输入: np.ndarray shape (N, 2)
    输出: np.ndarray shape (K, 2)
    """
    if len(points) == 0:
        return points
    n = len(points)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            # j 是否支配 i
            if (points[j, 0] <= points[i, 0] and points[j, 1] <= points[i, 1] and
                    (points[j, 0] < points[i, 0] or points[j, 1] < points[i, 1])):
                keep[i] = False
                break
    return points[keep]


def compute_metrics(algo_points, true_front, ref_point, usable_z2_factor=None):
    """计算一组解的 HV 和 IGD。

    Args:
        algo_points: np.ndarray (N, 2)，某算法找到的所有非支配解
        true_front:  np.ndarray (K, 2)，近似真值前沿（所有算法解的并集做非支配）
        ref_point:   tuple (z1_max*1.1, z2_max*1.1)
        usable_z2_factor: 若给定，剔除 Z2 > z2_min*factor 的极端解
    Returns:
        dict {hv, igd, n_pareto}
    """
    if len(algo_points) == 0:
        return {"hv": 0.0, "igd": float("inf"), "n_pareto": 0}

    # 过滤掉惩罚解
    valid = algo_points[(algo_points[:, 0] < 1e12) & (algo_points[:, 1] < 1e12)]
    if len(valid) == 0:
        return {"hv": 0.0, "igd": float("inf"), "n_pareto": 0}

    # 用参考点上限再剔一次（HV 计算时超过 ref 的点不贡献，但 IGD 会被拖累）
    in_ref = (valid[:, 0] <= ref_point[0]) & (valid[:, 1] <= ref_point[1])
    valid_in_ref = valid[in_ref]
    if len(valid_in_ref) == 0:
        return {"hv": 0.0, "igd": float("inf"), "n_pareto": 0}

    hv_calc = HV(ref_point=np.array(ref_point))
    igd_calc = IGD(true_front)

    hv = float(hv_calc(valid_in_ref))
    igd = float(igd_calc(valid_in_ref))

    return {"hv": hv, "igd": igd, "n_pareto": len(valid_in_ref)}


def build_true_front(all_algo_points_list, usable_z2_factor=5.0):
    """从所有算法的所有 run 的所有解，构造近似真值前沿。

    会剔除"超出可用决策区间"的极端解（Z2 > usable_z2_factor × Z2_min），
    这些点通常位于 Pareto 前沿的排队溃缩端点，对决策无意义，
    且会因稀疏性扭曲 IGD 指标。
    """
    if not all_algo_points_list:
        return np.empty((0, 2))
    combined = np.vstack(all_algo_points_list)
    valid = combined[(combined[:, 0] < 1e12) & (combined[:, 1] < 1e12)]
    if len(valid) == 0:
        return np.empty((0, 2))

    # 剔除 Z2 极端解（在可用决策区间外）
    z2_min = valid[:, 1].min()
    usable_mask = valid[:, 1] <= max(z2_min * usable_z2_factor, z2_min + 500)
    valid_usable = valid[usable_mask]
    if len(valid_usable) == 0:
        valid_usable = valid

    return non_dominated_filter(valid_usable)


def pareto_optimal_ratio(algo_points, true_front, tol=1e-6):
    """计算算法解中有多少落在真值前沿上（Pareto 最优解比率）。

    Args:
        algo_points: np.ndarray (N, 2)，某算法的所有解
        true_front:  np.ndarray (K, 2)，近似真值前沿
        tol: 浮点容忍

    Returns:
        float in [0, 1]: 算法解里属于真值前沿的比例
    """
    if len(algo_points) == 0 or len(true_front) == 0:
        return 0.0
    valid = algo_points[(algo_points[:, 0] < 1e12) & (algo_points[:, 1] < 1e12)]
    if len(valid) == 0:
        return 0.0
    hits = 0
    for p in valid:
        # 看 p 是否在 true_front 里（容忍浮点）
        diffs = np.abs(true_front - p)
        if (diffs.max(axis=1) <= tol).any():
            hits += 1
    return hits / len(valid)


def gamma_metric(algo_points, true_front):
    """收敛度量 γ̄（Deb 2002）：算法每个解到真值前沿最近欧氏距离的均值。

    返回 (gamma_mean, gamma_std)。值越小算法收敛越好。
    """
    if len(algo_points) == 0 or len(true_front) == 0:
        return float("inf"), 0.0
    valid = algo_points[(algo_points[:, 0] < 1e12) & (algo_points[:, 1] < 1e12)]
    if len(valid) == 0:
        return float("inf"), 0.0

    # 对每个 valid 点找到到 true_front 的最近距离
    # 用归一化欧氏距离避免量纲差异（Z1 ~1e6, Z2 ~1e3）
    z1_scale = max(true_front[:, 0].max() - true_front[:, 0].min(), 1.0)
    z2_scale = max(true_front[:, 1].max() - true_front[:, 1].min(), 1.0)
    dists = []
    for p in valid:
        dx = (true_front[:, 0] - p[0]) / z1_scale
        dy = (true_front[:, 1] - p[1]) / z2_scale
        d = np.sqrt(dx * dx + dy * dy).min()
        dists.append(d)
    dists = np.array(dists)
    return float(dists.mean()), float(dists.std())


def build_ref_point(all_algo_points_list, scale=1.1, usable_z2_factor=5.0):
    """参考点 = 可用决策区间内所有解的 (z1_max, z2_max) × scale。"""
    combined = np.vstack(all_algo_points_list)
    valid = combined[(combined[:, 0] < 1e12) & (combined[:, 1] < 1e12)]
    if len(valid) == 0:
        return (1.0, 1.0)
    z2_min = valid[:, 1].min()
    usable_mask = valid[:, 1] <= max(z2_min * usable_z2_factor, z2_min + 500)
    valid_usable = valid[usable_mask] if usable_mask.any() else valid
    return (float(valid_usable[:, 0].max() * scale),
            float(valid_usable[:, 1].max() * scale))
