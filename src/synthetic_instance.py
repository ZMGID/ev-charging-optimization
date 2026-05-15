"""合成实例生成器（仿 Zhang 等 2022 §5.1）。

CL10/CL20/CL30 各代表一个不同规模的算法对比测试问题，参数取自 Zhang 论文范围，
结合本项目寒区充电站参数适度调整。
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SyntheticInstance:
    """随机生成一个 EV 充电站选址-定容子问题。"""

    def __init__(self, n_demand, n_candidate, side_km, seed=1):
        self.n_demand = n_demand
        self.n_candidate = n_candidate
        self.side_km = side_km
        self.seed = seed

        rng = np.random.default_rng(seed)

        # 节点坐标（单位 km）
        self.demand_xy = rng.uniform(0, side_km, size=(n_demand, 2))
        self.cand_xy = rng.uniform(0, side_km, size=(n_candidate, 2))

        # 需求 λ（车/小时）：Zhang 用每天 U(50,300) 辆，这里换算到小时率
        daily_per_node = rng.uniform(50, 300, size=n_demand)
        self.lambdas = daily_per_node / 24.0

        # 固定成本 f_j：U(80, 120) 万元
        self.fixed_costs = rng.uniform(80e4, 120e4, size=n_candidate)
        # 单桩成本 p_j：U(12, 15) 万元
        self.var_costs = rng.uniform(12e4, 15e4, size=n_candidate)
        # 最大桩数 Q_j：U(10, 20)
        self.max_chargers = rng.integers(10, 21, size=n_candidate)

        # 距离矩阵（km）：欧氏 × 1.3 路网迂回系数
        dx = self.demand_xy[:, None, 0] - self.cand_xy[None, :, 0]
        dy = self.demand_xy[:, None, 1] - self.cand_xy[None, :, 1]
        self.dist_matrix = np.sqrt(dx * dx + dy * dy) * 1.3
        # 行程时间（min）：dist / 30 km/h × 60
        self.time_matrix = self.dist_matrix / 30.0 * 60.0

    @classmethod
    def cl10(cls, seed=1):
        return cls(n_demand=10, n_candidate=10, side_km=15.0, seed=seed)

    @classmethod
    def cl20(cls, seed=1):
        return cls(n_demand=20, n_candidate=20, side_km=20.0, seed=seed)

    @classmethod
    def cl30(cls, seed=1):
        return cls(n_demand=30, n_candidate=30, side_km=25.0, seed=seed)

    def __repr__(self):
        total_daily = self.lambdas.sum() * 24
        return (f"SyntheticInstance(n_demand={self.n_demand}, n_candidate={self.n_candidate}, "
                f"side={self.side_km}km, total_daily_demand={total_daily:.0f}, seed={self.seed})")


def build_model_from_instance(instance):
    """从 SyntheticInstance 构造一个不读 CSV 的 OptimizationModel 实例。

    注意：避免在文件顶部 import OptimizationModel（循环导入风险），延迟到函数内。
    """
    from src.objectives import OptimizationModel
    # 绕过 __init__（它会读 CSV），手动构造对象
    model = OptimizationModel.__new__(OptimizationModel)
    # 填充 OptimizationModel.__init__ 中定义的所有字段
    model.df_demand = pd.DataFrame({
        "demand_id": np.arange(instance.n_demand),
        "longitude": instance.demand_xy[:, 0],
        "latitude": instance.demand_xy[:, 1],
        "predicted_lambda": instance.lambdas,
    })
    model.df_candidate = pd.DataFrame({
        "candidate_id": np.arange(instance.n_candidate),
        "longitude": instance.cand_xy[:, 0],
        "latitude": instance.cand_xy[:, 1],
        "fixed_cost": instance.fixed_costs,
        "charger_cost": instance.var_costs,
        "max_chargers": instance.max_chargers,
    })
    model.df_od = None  # 合成模型不需要长表
    model.n_demands = instance.n_demand
    model.n_candidates = instance.n_candidate
    model.dist_matrix = instance.dist_matrix
    model.time_matrix = instance.time_matrix
    model.lambdas = instance.lambdas.copy()
    model.fixed_costs = instance.fixed_costs.copy()
    model.var_costs = instance.var_costs.copy()
    model.max_chargers = instance.max_chargers.copy()
    import config
    model.mu = config.AVG_SERVICE_RATE
    model.repair_enabled = True  # 调用方按需切换
    return model


if __name__ == "__main__":
    for name, factory in [("CL10", SyntheticInstance.cl10),
                           ("CL20", SyntheticInstance.cl20),
                           ("CL30", SyntheticInstance.cl30)]:
        inst = factory(seed=1)
        print(name, inst)
        print(f"  dist range: [{inst.dist_matrix.min():.2f}, {inst.dist_matrix.max():.2f}] km")
        print(f"  lambda range: [{inst.lambdas.min():.2f}, {inst.lambdas.max():.2f}] /h")
