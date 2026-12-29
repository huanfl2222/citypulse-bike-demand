"""全局配置与路径常量（锁定随机种子与单线程确定性环境，保证端到端逐位复现）。"""
import os
from pathlib import Path

# 强制在导入 numpy/scipy/sklearn/lightgbm 之前锁定单线程，消除 OpenMP / BLAS 多线程浮点规约顺序差异
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

SEED = 42
N_JOBS = 1

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT_DIR / "train.csv"
TEST_PATH = ROOT_DIR / "test.csv"

OUTPUT_DIR = ROOT_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
SUMMARY_PATH = OUTPUT_DIR / "metrics_summary.json"

SUBMISSION_PATH = ROOT_DIR / "submission.csv"
SUBMISSION_Q5_PATH = ROOT_DIR / "submission_q5.csv"

# 默认时间验证划分（严格预测未来 3 个月，且训练集均包含完整四季与 2011+2012 年份）
TEMPORAL_FOLDS = [
    {"name": "Fold1_2012Q1_2", "train_end": "2012-02-29", "val_start": "2012-03-01", "val_end": "2012-05-31"},
    {"name": "Fold2_2012Mid",  "train_end": "2012-04-30", "val_start": "2012-05-01", "val_end": "2012-07-31"},
    {"name": "Fold3_2012Late", "train_end": "2012-06-30", "val_start": "2012-07-01", "val_end": "2012-09-30"},
]

# 工作日通勤高峰小时（用于 Q4 漂移分析与特征构造）
COMMUTE_PEAK_HOURS = [7, 8, 9, 17, 18, 19]

# 基础可用特征（严格剔除存在目标泄露且测试集恒为 -1 的 station_load）
RAW_BASE_FEATURES = [
    "season", "yr", "mnth", "hr", "holiday",
    "weekday", "workingday", "weathersit",
    "temp", "atemp", "hum", "windspeed",
]


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
