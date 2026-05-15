"""算法对比实验主入口。

在 CL10/CL20/CL30 三个合成实例上对比:
  - 贪心启发式
  - 标准 NSGA-II (无修复算子,惩罚函数)
  - 改进 NSGA-II (启发式修复算子)
  - pymoo NSGA-II (业界标准 baseline)
  - ABC-NSGA-II (本文提出: 启发式播种 + λ-导向桩数变异)

每个 NSGA-II 变体独立跑 N_RUNS_NSGA 次,贪心确定性跑 1 次。
指标: HV / IGD / γ̄ / Pareto 解数 / 计算时间。

Usage:  python src/algorithm_comparison.py
Output: results/algorithm_comparison.csv
        results/analysis/algo_convergence_cl{10,20,30}.png
"""
import os
import sys
import time
import random
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang SC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

from src.synthetic_instance import SyntheticInstance, build_model_from_instance
from src.algorithms.greedy import greedy_solve
from src.algorithms.standard_nsga2 import StandardNSGA2
from src.algorithms.abc_nsga2 import ABCNSGA2
from src.algorithms.pymoo_nsga2 import run_pymoo_nsga2
from src.nsga2_custom import CustomNSGA2
from src.metrics import (compute_metrics, build_true_front, build_ref_point,
                          non_dominated_filter, pareto_optimal_ratio, gamma_metric)

OUT_DIR = "results/analysis"
os.makedirs(OUT_DIR, exist_ok=True)

# 论文主设置: 与 solver.py 对齐 (pop=150, gen=80, 5 次重复)
POP_SIZE = 150
N_GEN = 80
N_RUNS_NSGA = 5
COVERAGE_KM = 5.0


def make_problem(model):
    """构造一个轻量 problem 对象供 CustomNSGA2 使用。"""
    import config
    n_cand = model.n_candidates
    n_var = 2 * n_cand
    xl = np.zeros(n_var)
    xu = np.zeros(n_var)
    xu[:n_cand] = 1
    xu[n_cand:] = config.MAX_PILES_PER_STATION

    class _Problem:
        pass
    p = _Problem()
    p.model = model
    p.n_candidates = n_cand
    p.n_var = n_var
    p.xl = xl
    p.xu = xu
    return p


def run_nsga(algo_cls, model, seed, pop_size=POP_SIZE, n_gen=N_GEN):
    """跑一次 NSGA-II（改进或标准），返回 (pareto_points, elapsed_sec, history)。

    history: list of list of (z1, z2), 每代第一前沿的可行解快照
    """
    random.seed(seed)
    np.random.seed(seed)
    problem = make_problem(model)
    algo = algo_cls(problem, pop_size=pop_size, n_gen=n_gen)
    t0 = time.time()
    pop = algo.solve()
    elapsed = time.time() - t0
    pareto = [p for p in pop if p.rank == 0]
    pts = np.array([[p.objectives[0], p.objectives[1]] for p in pareto])
    history = getattr(algo, "history", [])
    return pts, elapsed, history


def run_one_instance(name, instance):
    """在一个合成实例上跑全部算法,返回原始结果字典。"""
    print(f"\n===== {name} =====")
    print(instance)
    results = {"greedy": [], "standard": [], "improved": [], "pymoo": [], "abc": []}

    # 1. 贪心(确定性,跑一次)
    model_g = build_model_from_instance(instance)
    model_g.repair_enabled = True
    t0 = time.time()
    x, c, z1, z2 = greedy_solve(model_g, coverage_km=COVERAGE_KM)
    elapsed_g = time.time() - t0
    pts_g = np.array([[z1, z2]])
    results["greedy"].append({"points": pts_g, "time": elapsed_g, "history": None})
    print(f"  Greedy: Z1={z1:,.0f} Z2={z2:.0f} ({elapsed_g:.2f}s)")

    # 2. 标准 NSGA-II (5 次)
    for seed in range(1, N_RUNS_NSGA + 1):
        model = build_model_from_instance(instance)
        model.repair_enabled = False   # 关掉修复
        pts, t, hist = run_nsga(StandardNSGA2, model, seed)
        results["standard"].append({"points": pts, "time": t, "history": hist})
        print(f"  Standard NSGA-II seed={seed}: {len(pts)} pareto, t={t:.1f}s")

    # 3. 改进 NSGA-II (5 次)
    for seed in range(1, N_RUNS_NSGA + 1):
        model = build_model_from_instance(instance)
        model.repair_enabled = True
        pts, t, hist = run_nsga(CustomNSGA2, model, seed)
        results["improved"].append({"points": pts, "time": t, "history": hist})
        print(f"  Improved NSGA-II seed={seed}: {len(pts)} pareto, t={t:.1f}s")

    # 4. pymoo NSGA-II (5 次,业界标准 baseline)
    #    放在 standard/improved 之后,保证现有 RNG 顺序不变,旧结果可重现
    for seed in range(1, N_RUNS_NSGA + 1):
        model = build_model_from_instance(instance)
        model.repair_enabled = False   # 公平对照: 与标准 NSGA-II 同配置
        t0 = time.time()
        pts, t, hist = run_pymoo_nsga2(model, seed=seed, pop_size=POP_SIZE, n_gen=N_GEN)
        results["pymoo"].append({"points": pts, "time": t, "history": hist})
        print(f"  pymoo NSGA-II seed={seed}: {len(pts)} pareto, t={t:.1f}s")

    # 5. ABC-NSGA-II (5 次,本文新方法)
    for seed in range(1, N_RUNS_NSGA + 1):
        model = build_model_from_instance(instance)
        model.repair_enabled = True    # 与改进版相同,差异仅在 init+mutation
        pts, t, hist = run_nsga(ABCNSGA2, model, seed)
        results["abc"].append({"points": pts, "time": t, "history": hist})
        print(f"  ABC-NSGA-II seed={seed}: {len(pts)} pareto, t={t:.1f}s")

    return results


def aggregate(name, results):
    """计算 HV/IGD 统计并返回 (summary_rows, true_front, ref_point, algo_all_pts)。"""
    all_pts = []
    for algo_key, runs in results.items():
        for run in runs:
            if len(run["points"]) > 0:
                all_pts.append(run["points"])

    true_front = build_true_front(all_pts)
    ref_point = build_ref_point(all_pts, scale=1.1)
    print(f"\n[{name}] true_front size={len(true_front)}, ref_point={ref_point}")

    summary_rows = []
    algo_all_pts = {}
    for algo_key, runs in results.items():
        hv_list, igd_list, n_pareto_list, time_list = [], [], [], []
        z1_min_list, z2_min_list = [], []
        ratio_list, gamma_mean_list, gamma_std_list = [], [], []
        per_run_pts = []
        for run in runs:
            pts = run["points"]
            m = compute_metrics(pts, true_front, ref_point)
            hv_list.append(m["hv"])
            igd_list.append(m["igd"])
            n_pareto_list.append(m["n_pareto"])
            time_list.append(run["time"])
            # 端点
            valid = pts[(pts[:, 0] < 1e12) & (pts[:, 1] < 1e12)] if len(pts) > 0 else pts
            if len(valid) > 0:
                z1_min_list.append(float(valid[:, 0].min()))
                z2_min_list.append(float(valid[:, 1].min()))
            else:
                z1_min_list.append(float("nan"))
                z2_min_list.append(float("nan"))
            # Pareto 最优解比率（用相对容忍：Z1 量级 1e6, Z2 量级 1e3）
            ratio = pareto_optimal_ratio_relative(pts, true_front)
            ratio_list.append(ratio)
            # γ̄ 收敛度量
            gm, gs = gamma_metric(pts, true_front)
            gamma_mean_list.append(gm)
            gamma_std_list.append(gs)
            per_run_pts.append(pts)
        algo_all_pts[algo_key] = per_run_pts

        summary_rows.append({
            "instance": name,
            "algorithm": {"greedy": "贪心启发式", "standard": "标准 NSGA-II",
                          "improved": "改进 NSGA-II",
                          "pymoo": "pymoo NSGA-II",
                          "abc": "ABC-NSGA-II"}[algo_key],
            "n_runs": len(runs),
            "n_pareto_mean": float(np.mean(n_pareto_list)),
            "pareto_optimal_ratio": float(np.mean(ratio_list)),
            "igd_mean": float(np.mean(igd_list)),
            "igd_std": float(np.std(igd_list)),
            "hv_mean": float(np.mean(hv_list)),
            "hv_std": float(np.std(hv_list)),
            "gamma_mean": float(np.mean(gamma_mean_list)),
            "gamma_std": float(np.mean(gamma_std_list)),
            "z1_min_mean": float(np.nanmean(z1_min_list)),
            "z2_min_mean": float(np.nanmean(z2_min_list)),
            "time_mean_s": float(np.mean(time_list)),
        })
    return summary_rows, true_front, ref_point, algo_all_pts


def pareto_optimal_ratio_relative(algo_points, true_front, z1_tol=0.01, z2_tol=0.01):
    """Pareto 最优解比率（相对容忍版）：以 true_front 量级的 1% 作为容忍。

    Zhang 用整数解所以严格匹配可行；我们用浮点 Z1（~1e6 量级），需要相对容忍。
    """
    if len(algo_points) == 0 or len(true_front) == 0:
        return 0.0
    valid = algo_points[(algo_points[:, 0] < 1e12) & (algo_points[:, 1] < 1e12)]
    if len(valid) == 0:
        return 0.0
    z1_scale = max(true_front[:, 0].max() - true_front[:, 0].min(), 1.0)
    z2_scale = max(true_front[:, 1].max() - true_front[:, 1].min(), 1.0)
    hits = 0
    for p in valid:
        dz1 = np.abs(true_front[:, 0] - p[0]) / z1_scale
        dz2 = np.abs(true_front[:, 1] - p[1]) / z2_scale
        if ((dz1 <= z1_tol) & (dz2 <= z2_tol)).any():
            hits += 1
    return hits / len(valid)


def plot_compare(name, algo_all_pts, true_front, save_path):
    """画三算法 Pareto 对比图。"""
    fig, ax = plt.subplots(figsize=(8, 5))
    styles = {
        "greedy":   dict(color="#999999", marker="x", s=120, label="贪心启发式", zorder=3),
        "standard": dict(color="#F44336", marker="s", s=40,  label="标准 NSGA-II", zorder=2),
        "improved": dict(color="#2196F3", marker="o", s=40,  label="改进 NSGA-II", zorder=2),
        "pymoo":    dict(color="#FF9800", marker="^", s=40,  label="pymoo NSGA-II", zorder=2),
        "abc":      dict(color="#4CAF50", marker="D", s=40,  label="ABC-NSGA-II", zorder=2),
    }

    # 把每个算法所有 run 的解 union 起来再做非支配过滤，画"代表性前沿"
    for key, runs_pts in algo_all_pts.items():
        all_pts = np.vstack([p for p in runs_pts if len(p) > 0])
        valid = all_pts[(all_pts[:, 0] < 1e12) & (all_pts[:, 1] < 1e12)]
        if len(valid) == 0:
            continue
        front = non_dominated_filter(valid)
        front = front[np.argsort(front[:, 0])]
        st = styles[key]
        ax.scatter(front[:, 0] / 1e4, front[:, 1], **st)
        if key != "greedy":
            ax.plot(front[:, 0] / 1e4, front[:, 1], color=st["color"], alpha=0.3, linewidth=1)

    ax.set_xlabel("年化 $Z_1$（万元/年）", fontsize=12)
    ax.set_ylabel("$Z_2$ 日总耗时（h/天）", fontsize=12)
    ax.set_title(f"{name}：三算法 Pareto 前沿对比", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"  Saved {save_path}")


def plot_convergence(name, results, ref_point, save_path):
    """画两个 NSGA-II 的收敛曲线（每代 HV 均值±标差）。"""
    from src.metrics import compute_metrics
    # 用 ref_point 计算每代每 run 的 HV；真值前沿对每代分别构造太昂贵，简化为只用 ref_point
    from pymoo.indicators.hv import HV
    hv_calc = HV(ref_point=np.array(ref_point))

    def hv_series(runs):
        """对一组 run（每个 run 的 history），返回 shape (n_runs, n_gen+1) 的 HV 矩阵。"""
        n_gen_max = max((len(r["history"]) for r in runs if r.get("history") is not None), default=0)
        if n_gen_max == 0:
            return None
        out = np.zeros((len(runs), n_gen_max))
        for i, r in enumerate(runs):
            hist = r.get("history") or []
            for g in range(n_gen_max):
                if g < len(hist) and hist[g]:
                    pts = np.array(hist[g])
                    in_ref = (pts[:, 0] <= ref_point[0]) & (pts[:, 1] <= ref_point[1])
                    pts_ok = pts[in_ref]
                    if len(pts_ok) > 0:
                        out[i, g] = float(hv_calc(pts_ok))
                    else:
                        out[i, g] = 0.0
                else:
                    out[i, g] = out[i, max(g - 1, 0)]  # carry-forward
        return out

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, color, label in [
        ("standard", "#F44336", "标准 NSGA-II"),
        ("improved", "#2196F3", "改进 NSGA-II"),
        ("pymoo",    "#FF9800", "pymoo NSGA-II"),
        ("abc",      "#4CAF50", "ABC-NSGA-II"),
    ]:
        mat = hv_series(results[key])
        if mat is None:
            continue
        gens = np.arange(mat.shape[1])
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)
        ax.plot(gens, mean / 1e9, color=color, linewidth=2, label=label)
        ax.fill_between(gens, (mean - std) / 1e9, (mean + std) / 1e9,
                        color=color, alpha=0.15)

    ax.set_xlabel("进化代数 Generation", fontsize=12)
    ax.set_ylabel("HV (×10⁹)", fontsize=12)
    ax.set_title(f"{name}:收敛速度对比 (每代 HV 均值,{N_RUNS_NSGA} 次重复)", fontsize=13)
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"  Saved {save_path}")


def main():
    factories = [
        ("CL10", SyntheticInstance.cl10(seed=42)),
        ("CL20", SyntheticInstance.cl20(seed=42)),
        ("CL30", SyntheticInstance.cl30(seed=42)),
    ]

    all_rows = []
    for name, inst in factories:
        results = run_one_instance(name, inst)
        rows, true_front, ref_point, algo_all_pts = aggregate(name, results)
        all_rows.extend(rows)
        # 仅保留收敛曲线（核心证据），删除 Pareto 散点图
        plot_convergence(name, results, ref_point,
                         os.path.join(OUT_DIR, f"algo_convergence_{name.lower()}.png"))

    df = pd.DataFrame(all_rows)
    out_csv = "results/algorithm_comparison.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
