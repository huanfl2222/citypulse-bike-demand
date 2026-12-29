# CityPulse AI · 共享单车小时级需求预测（课程大作业与交互式成果展示存档）

北方工业大学《机器学习》期末大作业：**共享单车小时级需求预测：从回归基线到分布漂移下的可信预测与调度决策（Q1–Q5）** 完整项目与多版本交互式 HTML 成果展示存档仓库。

---

## 一、交互式 HTML 成果展示（零 CDN 依赖，克隆后双击即看）

所有展示页面均已做离线自包含化处理（不依赖任何外部 CDN），内置右下角深/浅色主题切换：

| 展示页 | 风格与定位 | 适用场景 |
|---|---|---|
| [`index.html`](./index.html) | **苹果官网产品宣传页风格**（含 Apple Silicon 风格 3D 协同核心渲染图、60fps 实时波形/光学棱镜 Canvas、口播提词与专业规格抽屉） | 给非专业人员、朋友或业务听众展示 |
| [`story-deck.html`](./story-deck.html) | **7 幕大白话互动幻灯片**（键盘 `← / →` 翻页、口播提词开关、术语对照开关、100 天单车老板派车小游戏） | 现场投屏演讲 / 3 分钟通俗汇报 |
| [`monograph.html`](./monograph.html) | **数据新闻杂志长文版**（24 小时极坐标时钟、动画回放梯度下降、三轨同步变点监测仪、飓风桑迪透视与双图报童博弈台） | 深度阅读 / 作品集展示 |
| [`dashboard.html`](./dashboard.html) | **Q1–Q5 完整成果仪表盘**（6 标签结构化呈现全部数据审计、消融实验与表 1–11 精确量化指标） | 核查各小问完整实验数据 |

---

## 二、完整项目目录与一键复现

```text
.
├── index.html / story-deck.html / monograph.html / dashboard.html  # 4 版离线交互展示页
├── assets/                                                         # 展示页样式、主题脚本与 3D 概念图
├── code/                                                           # Q1–Q5 完整可复现 Python 代码（详见 code/README.md）
│   ├── config.py                  # 随机种子 (SEED=42) 与单线程确定性配置
│   ├── utils.py                   # 数据清洗、90 维增强特征与七模型超集集成
│   ├── q1_eda_audit.py            # Q1 数据审计与探索可视化
│   ├── q2_linear_numpy.py         # Q2 纯 NumPy 线性回归（OLS / Ridge / Mini-batch GD）
│   ├── q3_validation_trees.py     # Q3 三折 3 个月前滚时序验证、四层特征消融与模型对比
│   ├── q4_drift_decomposition.py  # Q4 训练/监测零重叠纯样本外变点检测、受控漂移消融与 K-means
│   ├── q5_uncertainty_dispatch.py # Q5 局部尺度 CQR 90% 区间、OOD 极端天气诊断与报童 Q75 调度
│   └── run_all.py                 # 一键按顺序运行 Q1 -> Q5
├── outputs/
│   ├── metrics_summary.json       # Q1–Q5 全部量化指标汇总
│   └── figures/                   # 全部 10 张高清实验图表
├── train.csv / test.csv           # 原始训练集（15,333 行）与测试集（2,168 行）
├── submission.csv                 # 最终点预测提交（2,168 行）
├── submission_q5.csv              # 点预测 + 90% 区间 + Q75 调度提交（2,168 行）
├── report.pdf                     # 10 页正式实验报告
├── ai_usage.md                    # 大模型使用申报与两轮独立审阅 11 项纠偏记录
└── 期末大作业_共享单车需求预测_AML.md # 课程大作业题目要求
```

### 本地复现

```bash
git clone https://github.com/huanfl2222/citypulse-bike-demand.git
cd citypulse-bike-demand
python code/run_all.py
```

详细依赖版本（`Python 3.12.2` / `numpy 2.5.4` / `pandas 3.0.5` / `scikit-learn 1.10.0` / `lightgbm 4.7.0`）与单线程确定性配置见 [`code/README.md`](./code/README.md)。

---

## 三、核心量化结果速览

- **Q1 数据审计**：识别并清洗 122 条重复行、气温未归一化（原表 145 行 / 去重 144h）、`station_load` 目标泄露（训练 `r = 0.9958`，测试全为 `-1.0`）、`2011-03-10` 湿度归零 22h、`2012-08-17` 体感温度冻结 24h 等 7 类隐性问题。
- **Q2 纯 NumPy 线性回归**：One-Hot + `log(1+cnt)` 将 3 个月前瞻验证 RMSLE 由 `1.31027` 降至 `0.60211`（嵌套选参 `α=1000`）；退火小批量 GD 与闭式解参数相对误差 `0.50%`。
- **Q3 验证与集成**：三折 3 个月前滚时序验证揭露随机 5 折乐观偏差（`+0.0214`）与 `station_load` 泄露崩溃（`0.2091 → 2.9343`）；Stage-1 加性 + Stage-2 七模型异构集成 3 折均值 **`0.33358`**。
- **Q4 分布漂移与分解**：`≤ 2012-05-31` 训练、6 月起纯样本外双窗一致检出会员突变切点 **`2012-08-11`**（工作日通勤高峰 `08-10`，相对基模型 `-17.99%`）；整月 `2012-09` 同窗受控开漂移由 `0.25590` 降至 **`0.25322`**。
- **Q5 区间量化与报童调度**：局部尺度 CQR + 非对称 OOD 应对飓风桑迪（17/36h 触发）；非对称成本 $c_u = 3c_o \Rightarrow Q_{0.75}$ 下，`LocSig75` 在 9 月重训验证上较点预测直降成本 **`34.46%`**（`51.24 → 33.59`）。
