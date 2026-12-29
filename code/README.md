# 共享单车小时级需求预测（Q1–Q5 可复现代码说明）

## 1. 原始数据放置位置与目录结构

请将课程下发的原始数据文件 `train.csv` 与 `test.csv` 放置于**项目根目录**（即与 `code/` 目录平级）：

```text
<项目根目录>/
├── train.csv                    # 原始训练集（15,333 行，需用户/助教自备）
├── test.csv                     # 原始测试集（2,168 行，需用户/助教自备）
└── code/
    ├── README.md                # 本说明文档
    ├── config.py                # 随机种子、单线程锁定与路径配置
    ├── utils.py                 # 清洗、90 维增强特征与确定性七模型超集集成
    ├── q1_eda_audit.py          # Q1 数据审计、全字段统计导出与探索可视化
    ├── q2_linear_numpy.py       # Q2 纯 NumPy 线性回归（OLS/GD/Ridge）
    ├── q3_validation_trees.py   # Q3 时序验证、特征可获取性消融与模型族对比
    ├── q4_drift_decomposition.py# Q4 严格样本外变点检测、受控漂移消融与分解
    ├── q5_uncertainty_dispatch.py# Q5 严格固定模型/重训对照 Split CQR、统一极端天气评估与报童调度
    └── run_all.py               # 一键按顺序运行 Q1 -> Q5
```

> 代码中的路径由 `code/config.py` 通过 `Path(__file__).resolve().parent.parent` 自动解析，因此从项目根目录运行 `python code/run_all.py` 或从 `code/` 目录运行 `python run_all.py` 均可正确定位 `train.csv` 与 `test.csv`。

---

## 2. 精确依赖版本与确定性线程设置

为保证实验报告、指标 JSON 与两份提交 CSV **同环境多次运行逐位一致**，代码采用如下固定配置：

- **实测复现环境版本**：
  - `Python 3.12.2`
  - `numpy 2.5.4`
  - `pandas 3.0.5`
  - `scipy 1.17.1`
  - `matplotlib 3.11.2`
  - `scikit-learn 1.10.0`
  - `lightgbm 4.7.0`
- **随机种子与线程锁定**（详见 `code/config.py` 与 `code/utils.py`）：
  - 全局随机种子：`SEED = 42`
  - 线程环境变量（在导入 `numpy` / `sklearn` / `lightgbm` 之前自动设置）：
    `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `LOKY_MAX_CPU_COUNT=1`
  - 模型确定性参数：所有树模型固定 `N_JOBS = 1`；所有 LightGBM 模型显式开启 `deterministic=True` 与 `force_row_wise=True`。
  - 注：在相同依赖版本下连续清空 `outputs/` 重跑两次可实现逐字节一致；若在不同主/次版本的 `scikit-learn` 或 `lightgbm` 下运行，直方图分桶或底层实现变化可能引入约 `1e-4` 级别的数值差异（属跨版本正常现象）。

---

## 3. 运行顺序

在项目根目录下执行：

```powershell
# 方式一：一键按顺序运行 Q1 -> Q5 全流程（推荐）
python code/run_all.py

# 方式二：分小问依次单独运行（严格保持 Q1 -> Q5 顺序）
python code/q1_eda_audit.py
python code/q2_linear_numpy.py
python code/q3_validation_trees.py
python code/q4_drift_decomposition.py
python code/q5_uncertainty_dispatch.py
```

---

## 4. 核心方法与输出产物

1. **90 维增强特征工程与可获取性分层**（`utils.py`）：覆盖基础日历/气象、邻日历联动、华盛顿 D.C. 天文日照与连续小时网格气象动力学，并在 Q3.3 中显式区分课程离线测试表条件（90 维）与剔除缺测结构（87 维）、去除显式前瞻与整日聚合天气（73 维）、纯日历日照（37 维）的分层对照。
2. **严格无穿越的变点检测与受控漂移消融**（`q4_drift_decomposition.py`）：训练期与监测期零重叠（`<= 2012-05-31` 训练、6 月起纯样本外监测），验证折仅用各自训练截止日前数据检测变点，并在 `2012-09` 整月上开展相同模型开关漂移项的受控消融。
3. **Stage-1 加性成长/季节/漂移 + Stage-2 七模型多族异构集成**（`utils.py::predict_super_ensemble_log`）。
4. **残差中心化局部尺度共形预测（Locally-Weighted Residual CQR）与报童 Q75 调度**（`q5_uncertainty_dispatch.py`）：同时报告严格固定模型 Split CQR 与并入校准集重训近似版、统一口径的极端天气分析、以及单一尺度 `LocSig75` 与残差分位数对比。

运行完成后将在项目根目录及 `outputs/` 生成：
- `outputs/metrics_summary.json`：含运行环境、Q1 全字段统计及 Q1–Q5 全部量化指标
- `outputs/figures/`：Q1–Q5 全部 10 张高清实验图表
- `submission.csv`：测试集最终点预测（`id,cnt`，2,168 行）
- `submission_q5.csv`：测试集点预测 + 90% 局部尺度 CQR+OOD 区间 + Q75 调度方案（`id,cnt,lower,upper,dispatch`，2,168 行）
