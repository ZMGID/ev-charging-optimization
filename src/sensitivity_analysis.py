"""
敏感性分析:扰动 config.py 里的关键参数,记录 Pareto 前沿端点的变化。
固定 random seed,保证不同参数下的结果差异可以归因到参数本身。

Usage: python src/sensitivity_analysis.py
Output: results/sensitivity_analysis.csv
"""
import numpy as np
import pandas as pd
import random
import sys
import os
import importlib

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_one(label, overrides, seed=42, pop_size=150, n_gen=80):
    """运行一次 NSGA-II,返回 Pareto 关键统计。"""
    # 固定随机源(必须在每次运行前重置)
    random.seed(seed)
    np.random.seed(seed)

    # 重新载入 config 模块,然后应用 override
    import config
    importlib.reload(config)
    saved = {}
    for k, v in overrides.items():
        if not hasattr(config, k):
            raise KeyError(f"config has no attribute {k}")
        saved[k] = getattr(config, k)
        setattr(config, k, v)

    # 重新 import 依赖 config 的模块,确保它们看到最新值
    from src import objectives, optimization_problem, nsga2_custom
    importlib.reload(objectives)
    importlib.reload(optimization_problem)
    importlib.reload(nsga2_custom)

    problem = optimization_problem.EVChargingProblem()
    algo = nsga2_custom.CustomNSGA2(problem, pop_size=pop_size, n_gen=n_gen)

    print(f"\n=== {label} === overrides={overrides}")
    final_pop = algo.solve()
    pareto = [p for p in final_pop if p.rank == 0]

    # 用 evaluate_detailed 反算每个解的一次性净投资
    model = problem.model
    rows = []
    n_cand = model.n_candidates
    for p in pareto:
        x_vec = np.asarray(p.x, dtype=int)
        c_vec = np.asarray(p.c, dtype=int)
        d = model.evaluate_detailed(x_vec, c_vec) or {}
        rows.append({
            "z1_annual": p.objectives[0],
            "z2_hours": p.objectives[1],
            "n_stations": int(x_vec.sum()),
            "n_piles": int(d.get("repaired_c", c_vec).sum()),
            "capex_total": d.get("capex_total", np.nan),
            "capex_net": d.get("capex_net", np.nan),
            "subsidy_total": d.get("subsidy_total", np.nan),
            "avg_wait_min": d.get("avg_wait_time_minutes", np.nan),
        })
    df = pd.DataFrame(rows).sort_values("z1_annual").reset_index(drop=True)

    cheapest = df.iloc[0]
    fastest = df.iloc[-1]
    summary = {
        "scenario": label,
        "n_pareto": len(df),
        "z1_min_wan": cheapest["z1_annual"] / 1e4,
        "z1_max_wan": fastest["z1_annual"] / 1e4,
        "capex_net_min_wan": cheapest["capex_net"] / 1e4,
        "capex_net_max_wan": fastest["capex_net"] / 1e4,
        "z2_min_h": fastest["z2_hours"],
        "z2_max_h": cheapest["z2_hours"],
        "n_stations_min": int(cheapest["n_stations"]),
        "n_stations_max": int(fastest["n_stations"]),
        "n_piles_min": int(cheapest["n_piles"]),
        "n_piles_max": int(fastest["n_piles"]),
        "avg_wait_min_at_cheapest": cheapest["avg_wait_min"],
        "avg_wait_min_at_fastest": fastest["avg_wait_min"],
    }

    # 还原 config(避免污染下一次运行)
    for k, v in saved.items():
        setattr(config, k, v)

    return summary


def main():
    scenarios = [
        # 基准
        ("baseline", {}),

        # 参数1: 折现率 r (config.DISCOUNT_RATE)
        ("r=6%",  {"DISCOUNT_RATE": 0.06}),
        ("r=10%", {"DISCOUNT_RATE": 0.10}),

        # 参数2: 建设补贴单价 (config.SUBSIDY_BUILD_CITY)
        ("subsidy=0",   {"SUBSIDY_BUILD_CITY": 0}),
        ("subsidy=600", {"SUBSIDY_BUILD_CITY": 600}),  # 示范站口径

        # 参数3: 服务率 μ (config.AVG_SERVICE_RATE);代表充电技术升级
        ("mu=1.5",  {"AVG_SERVICE_RATE": 1.5}),  # 慢一些
        ("mu=3.0",  {"AVG_SERVICE_RATE": 3.0}),  # 超充等效
    ]

    results = []
    for label, overrides in scenarios:
        try:
            s = run_one(label, overrides)
            results.append(s)
            print(f"  → {s}")
        except Exception as e:
            print(f"  ! {label} failed: {e}")

    df = pd.DataFrame(results)
    out = "results/sensitivity_analysis.csv"
    os.makedirs("results", exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
