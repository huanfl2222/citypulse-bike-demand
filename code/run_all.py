"""一键按顺序运行 Q1 -> Q5 全流程，生成图表、指标汇总与最终提交文件（单线程确定性可复现）。"""
import time

import config  # noqa: F401 - 优先设置单线程环境变量，保证端到端逐位复现
from utils import record_environment
from q1_eda_audit import run_q1
from q2_linear_numpy import run_q2
from q3_validation_trees import run_q3
from q4_drift_decomposition import run_q4
from q5_uncertainty_dispatch import run_q5


def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print("开始运行《机器学习》期末大作业（共享单车小时级需求预测 Q1–Q5 确定性全流程）")
    print("=" * 72)

    env = record_environment()
    print(f"运行环境: Python {env['python']}, numpy {env['numpy']}, pandas {env['pandas']}, "
          f"scikit-learn {env['scikit_learn']}, lightgbm {env['lightgbm']} | "
          f"SEED={env['seed']}, N_JOBS={env['n_jobs']}, OMP_NUM_THREADS={env['OMP_NUM_THREADS']}")

    run_q1()
    run_q2()
    run_q3()
    run_q4()
    run_q5()

    elapsed = time.time() - t0
    print("\n" + "=" * 72)
    print(f"全流程 Q1–Q5 运行完成！总耗时: {elapsed:.1f} 秒")
    print("=" * 72)


if __name__ == "__main__":
    main()
