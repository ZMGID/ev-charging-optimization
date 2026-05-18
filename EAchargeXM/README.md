# EV Charge Optimizer · ev-charge-optimizer

面向"碳中和"的电动汽车充电站**选址-定容协同优化** Web 应用。
基于一份毕业论文的方法体系包装而成,**默认演示吉林市**,评委亦可输入其他城市与参数,
触发完整管道:高德 POI 网格采集 → K-Means 聚类 → 高德 OD 矩阵 → NSGA-II 多目标优化 → Pareto + 方案 C 选址图。

## 双目标模型

- **Z₁ — 一次性净投资** (万元): 土地 + 设备 + 站内/外接电 + 土建 − 建设补贴
- **Z₂ — 系统日总耗时** (小时/天): 全市每日 行驶时间 + M/M/c 排队等待时间
- 约束: 等待时间 ≤ 15 分钟 (Wq),服务半径 ≤ 5 km,ρ &lt; 1

NSGA-II 内置容量修复:不可行解先尝试调大单站桩数 (≤ 20),仍超界则惩罚 1e15。

## 快速开始 (本地)

```bash
git clone <repo>
cd ev-charge-optimizer
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 配置高德 API Key (默认演示无需,新建运行需要)
cp .env.example .env
# 编辑 .env,填入 AMAP_KEY=<your-key>
export AMAP_KEY=$(grep AMAP_KEY .env | cut -d= -f2)

uvicorn app.main:app --reload --port 8000
# 浏览器打开 http://localhost:8000
```

## Docker 部署

```bash
# 1. 在服务器上拉代码
git clone <repo>
cd ev-charge-optimizer

# 2. 配置 .env
cp .env.example .env
# 编辑 AMAP_KEY

# 3. 启动
docker compose up -d --build

# 4. 反向代理(可选,Nginx 示例)
# server {
#     server_name your-domain;
#     location / { proxy_pass http://127.0.0.1:8000; }
# }
```

容器会在首次构建时**预渲染吉林市演示图**,首屏秒开。`runs/` 目录映射出容器,
答辩当天评委提交的运行结果会落到主机磁盘,可在答辩后归档分析。

## 高德 API Key

到 [https://lbs.amap.com/](https://lbs.amap.com/) 申请「Web 服务」类型的 Key (个人开发者免费额度足以应付答辩演示)。
项目调用以下接口:

- `place/around` — POI 网格采集
- `distance` — OD 距离矩阵
- `staticmap` — 选址图底图 (没有 Key 会自动降级到 OSM,再不行用白底)

## 项目结构

```
ev-charge-optimizer/
├── app/                          # FastAPI + Jinja2 + HTMX
│   ├── main.py                   # 路由
│   ├── services/
│   │   ├── jobs.py               # 后台任务管理 + 进度状态
│   │   └── demo.py               # 吉林市演示模式
│   ├── templates/                # HTML
│   └── static/css/style.css
├── core/                         # 模型核心
│   ├── config.py                 # 经济/技术参数 + RunConfig
│   ├── objectives.py             # Z1/Z2 + 修复
│   ├── queueing.py               # M/M/c
│   ├── solver.py                 # NSGA-II 入口
│   ├── plots.py                  # Pareto + 方案 C 选址图
│   └── algorithms/
│       ├── problem.py            # pymoo ElementwiseProblem
│       └── nsga2.py              # 自实现 NSGA-II
├── data_pipeline/                # 数据采集流水线
│   ├── collect.py                # 高德 POI 网格抓取
│   ├── cluster.py                # K-Means + 候选抽稀
│   ├── od_matrix.py              # 高德 OD
│   └── standardize.py            # 三表标准化
├── examples/jilin/               # 打包的吉林市演示数据
├── runs/                         # 运行输出 (gitignore)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 输出文件

每次运行落到 `runs/<job_id>/` 下:

- `figures/pareto_front.png` — Pareto 前沿 + 5 个代表方案
- `figures/solution_c_layout.png` — **均衡折中方案 C 选址与容量配置图**
- `results/pareto_solutions.csv` — Pareto 解集 (含决策向量 x/c)
- `results/representative_solutions.csv` — 5 个代表方案诊断
- `results/pareto_diagnostics.csv` — 每个解的诊断(等待时间、覆盖、桩数等)
- `standardized/` — `Do_demand_table.csv` / `Cj_candidate_table.csv` / `Dij_od_table.csv`

## 二次开发

- 经济/技术参数(贴现率、设备价、补贴等)在 `core/config.py` 顶部,改完直接重跑
- 添加新代表方案?在 `core/plots.py:pick_representatives` 内加一行
- 想换前端?所有页面在 `app/templates/`,后端只输出 PNG / CSV / 进度 JSON

## 致谢

模型与数据流水线源自论文《面向"碳中和"的电动汽车充电站选址-定容优化模型研究》。
Web 包装为答辩演示而做。
