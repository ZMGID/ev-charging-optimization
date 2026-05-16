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
import shutil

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
        repaired_x = d.get("repaired_x", x_vec)
        repaired_c = d.get("repaired_c", c_vec)
        rows.append({
            "z1_annual": p.objectives[0],
            "z2_hours": p.objectives[1],
            "n_stations": int(repaired_x.sum()),
            "n_piles": int(repaired_c.sum()),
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


def run_one_pareto(label, overrides, seed=42, pop_size=150, n_gen=80):
    """运行一次 NSGA-II，返回完整 Pareto 解列表（含 z1_annual, z2_hours, capex_net）。"""
    random.seed(seed)
    np.random.seed(seed)

    import config
    importlib.reload(config)
    saved = {}
    for k, v in overrides.items():
        if not hasattr(config, k):
            raise KeyError(f"config has no attribute {k}")
        saved[k] = getattr(config, k)
        setattr(config, k, v)

    from src import objectives, optimization_problem, nsga2_custom
    importlib.reload(objectives)
    importlib.reload(optimization_problem)
    importlib.reload(nsga2_custom)

    problem = optimization_problem.EVChargingProblem()
    algo = nsga2_custom.CustomNSGA2(problem, pop_size=pop_size, n_gen=n_gen)

    print(f"\n=== {label} === overrides={overrides}")
    final_pop = algo.solve()
    pareto = [p for p in final_pop if p.rank == 0]

    model = problem.model
    rows = []
    for p in pareto:
        x_vec = np.asarray(p.x, dtype=int)
        c_vec = np.asarray(p.c, dtype=int)
        d = model.evaluate_detailed(x_vec, c_vec) or {}
        rows.append({
            "label": label,
            "z1_annual": p.objectives[0],
            "z2_hours": p.objectives[1],
            "capex_net": d.get("capex_net", np.nan),
        })

    for k, v in saved.items():
        setattr(config, k, v)

    return pd.DataFrame(rows).sort_values("z1_annual").reset_index(drop=True)


def plot_pareto_group(pareto_frames, title, filename, xlabel=r"年化 $Z_1$ (万元/年)", ylabel=r"$Z_2$ 日总耗时 (小时/天)", ylim=None):
    """将同一组的多条 Pareto 曲线画在一张图上。"""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'Heiti TC', 'SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False
    matplotlib.rcParams['mathtext.fontset'] = 'cm'

    fig, ax = plt.subplots(figsize=(8, 5))
    styles = [
        dict(color="#2196F3", marker="o", linestyle="-",  linewidth=2, markersize=5),
        dict(color="#F44336", marker="s", linestyle="--", linewidth=2, markersize=5),
        dict(color="#4CAF50", marker="^", linestyle=":",  linewidth=2, markersize=5),
    ]
    for i, (lbl, df) in enumerate(pareto_frames):
        df_s = df.sort_values("z1_annual")
        ax.plot(df_s["z1_annual"] / 1e4, df_s["z2_hours"],
                label=lbl, **styles[i % len(styles)])

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.tight_layout()
    out = f"results/analysis/{filename}"
    plt.savefig(out, dpi=200)
    plt.close()
    os.makedirs("LWBX/images", exist_ok=True)
    shutil.copyfile(out, f"LWBX/images/{filename}")
    print(f"  Saved {out}")


def main():
    # ── 场景定义 ──────────────────────────────────────────────────────────
    # 分组：每组 3 条曲线（低/基准/高），对应 Zhang 等的做法
    groups = [
        {
            "title": "需求总量敏感性（TOTAL_EV_FLOW）",
            "filename": "sensitivity_ev_flow.png",
            "scenarios": [
                ("需求-20%（3261次/天）", {"TOTAL_EV_FLOW": int(4076 * 0.8)}),
                ("基准（4076次/天）",      {}),
                ("需求+20%（4891次/天）", {"TOTAL_EV_FLOW": int(4076 * 1.2)}),
            ],
        },
        {
            "title": "设备单价敏感性（CHARGER_COST_PER_PILE）",
            "filename": "sensitivity_charger_cost.png",
            "scenarios": [
                ("设备价-30%（31850元/桩）", {"CHARGER_COST_PER_PILE": int(45500 * 0.7)}),
                ("基准（45500元/桩）",        {}),
                ("设备价+30%（59150元/桩）", {"CHARGER_COST_PER_PILE": int(45500 * 1.3)}),
            ],
        },
        {
            "title": "服务率敏感性（AVG_SERVICE_RATE μ）",
            "filename": "sensitivity_mu.png",
            "scenarios": [
                ("μ=1.5（慢充/寒区衰减）", {"AVG_SERVICE_RATE": 1.5}),
                ("μ=2.0（基准）",           {}),
                ("μ=3.0（超充等效）",       {"AVG_SERVICE_RATE": 3.0}),
            ],
        },
        {
            "title": "建设补贴敏感性（SUBSIDY_BUILD_CITY）",
            "filename": "sensitivity_subsidy.png",
            "scenarios": [
                ("无补贴（0元/kW）",      {"SUBSIDY_BUILD_CITY": 0}),
                ("基准（300元/kW）",       {}),
                ("补贴翻倍（600元/kW）",  {"SUBSIDY_BUILD_CITY": 600}),
            ],
        },
    ]

    all_summary = []
    all_pareto = []
    os.makedirs("results/analysis", exist_ok=True)

    for grp in groups:
        pareto_frames = []
        for label, overrides in grp["scenarios"]:
            try:
                df_p = run_one_pareto(label, overrides)
                pareto_frames.append((label, df_p))

                df_p_save = df_p.copy()
                df_p_save["group"] = grp["title"]
                all_pareto.append(df_p_save)

                cheapest = df_p.iloc[0]
                fastest  = df_p.iloc[-1]
                all_summary.append({
                    "group":   grp["title"],
                    "scenario": label,
                    "n_pareto": len(df_p),
                    "z1_min_wan":       cheapest["z1_annual"] / 1e4,
                    "z1_max_wan":       fastest["z1_annual"]  / 1e4,
                    "capex_net_min_wan": cheapest["capex_net"] / 1e4,
                    "z2_min_h":  fastest["z2_hours"],
                    "z2_max_h":  cheapest["z2_hours"],
                })
            except Exception as e:
                print(f"  ! {label} failed: {e}")

        if pareto_frames:
            plot_pareto_group(pareto_frames, grp["title"], grp["filename"])

    df_out = pd.DataFrame(all_summary)
    out = "results/sensitivity_analysis.csv"
    df_out.to_csv(out, index=False)
    print(f"\nSaved {out}")
    print(df_out.to_string(index=False))

    if all_pareto:
        pd.concat(all_pareto, ignore_index=True).to_csv(
            "results/sensitivity_pareto_points.csv", index=False)
        print("Saved results/sensitivity_pareto_points.csv")


if __name__ == "__main__":
    main()
