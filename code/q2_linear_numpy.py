"""Q2: 仅用 NumPy 从零实现线性回归（OLS闭式解、小批量GD、Ridge闭式解）与系统对比实验。"""
from typing import Dict, List, Tuple

import config  # noqa: F401 - 优先设置单线程环境变量
from config import FIG_DIR, SEED, ensure_dirs

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import clean_datasets, load_raw_data, rmsle, setup_plot_style, update_summary


class NumpyLinearRegressor:
    """严格仅基于 NumPy 实现的线性回归器（支持 OLS 闭式解、Ridge 闭式解、小批量梯度下降）。"""

    def __init__(self, l2_alpha: float = 0.0):
        self.l2_alpha = float(l2_alpha)
        self.w: np.ndarray | None = None  # shape: (d + 1,), w[0] 为截距项（不施加 L2 正则）

    @staticmethod
    def _add_bias(X: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((X.shape[0], 1), dtype=float), X])

    def fit_closed_form(self, X: np.ndarray, y: np.ndarray) -> "NumpyLinearRegressor":
        """闭式解：w = (X^T X + alpha * I_no_bias)^{-1} X^T y（alpha=0 时退化为 OLS，使用 lstsq 保障数值稳定）。"""
        Xb = self._add_bias(X)
        d = Xb.shape[1]
        if self.l2_alpha == 0.0:
            self.w, *_ = np.linalg.lstsq(Xb, y, rcond=None)
        else:
            reg = self.l2_alpha * np.eye(d, dtype=float)
            reg[0, 0] = 0.0  # 截距项不参与 L2 惩罚
            self.w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
        return self

    def fit_minibatch_gd(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lr: float = 0.05,
        batch_size: int = 256,
        epochs: int = 120,
        seed: int = SEED,
    ) -> List[float]:
        """小批量随机梯度下降，返回每个 epoch 的训练目标函数（MSE/2 + 0.5*alpha/n*||w_1:||^2）历史。"""
        rng = np.random.default_rng(seed)
        Xb = self._add_bias(X)
        n, d = Xb.shape
        self.w = np.zeros(d, dtype=float)
        loss_history: List[float] = []

        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = Xb[idx]
                yb = y[idx]
                err = xb @ self.w - yb
                grad = (xb.T @ err) / len(idx)
                if self.l2_alpha > 0.0:
                    reg_grad = (self.l2_alpha / n) * self.w
                    reg_grad[0] = 0.0
                    grad = grad + reg_grad
                self.w -= lr * grad

            full_err = Xb @ self.w - y
            mse_half = 0.5 * float(np.mean(full_err ** 2))
            if self.l2_alpha > 0.0:
                mse_half += 0.5 * (self.l2_alpha / n) * float(np.sum(self.w[1:] ** 2))
            if not np.isfinite(mse_half) or mse_half > 1e12:
                loss_history.append(float("nan"))
                break
            loss_history.append(mse_half)
        return loss_history

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.w is not None
        return self._add_bias(X) @ self.w


def build_numeric_features(df: pd.DataFrame) -> np.ndarray:
    cols = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
    return df[cols].to_numpy(dtype=float)


def build_onehot_features(df: pd.DataFrame) -> np.ndarray:
    """
    纯 NumPy 构造 One-Hot 编码特征（drop-first 避免多重共线性）：
    - 离散周期/类别变量：hr (24), mnth (12), weekday (7), season (4), weathersit (4)
    - 二元变量：yr, holiday, workingday
    - 连续变量：temp, atemp, hum, windspeed
    """
    parts: List[np.ndarray] = []
    cat_specs = [
        ("hr", list(range(24))),
        ("mnth", list(range(1, 13))),
        ("weekday", list(range(7))),
        ("season", [1, 2, 3, 4]),
        ("weathersit", [1, 2, 3, 4]),
    ]
    for col, categories in cat_specs:
        vals = df[col].to_numpy()
        for cat in categories[1:]:  # drop-first 防止与截距项完全共线
            parts.append((vals == cat).astype(float)[:, None])

    for col in ["yr", "holiday", "workingday", "temp", "atemp", "hum", "windspeed"]:
        parts.append(df[col].to_numpy(dtype=float)[:, None])

    return np.hstack(parts)


def build_onehot_with_interactions(df: pd.DataFrame) -> np.ndarray:
    """在 One-Hot 基础上增加 hr x workingday 交互项与 temp^2（供 Q3 线性模型强基线对比）。"""
    base = build_onehot_features(df)
    parts = [base]
    hr = df["hr"].to_numpy()
    wd = df["workingday"].to_numpy()
    for h in range(24):
        parts.append(((hr == h) & (wd == 1)).astype(float)[:, None])
    parts.append((df["temp"].to_numpy(dtype=float) ** 2)[:, None])
    return np.hstack(parts)


def standardize_fit_transform(X_train: np.ndarray, X_val: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (X_train - mean) / std, (X_val - mean) / std, mean, std


def run_q2() -> Dict:
    ensure_dirs()
    setup_plot_style()

    train_raw, test_raw = load_raw_data()
    train, _, _ = clean_datasets(train_raw, test_raw)

    # 采用严格时间划分评估 Q2：
    # - 外部测试/评估窗口：val = 2012-07-01 ~ 2012-09-30（train <= 2012-06-30）
    # - 内部嵌套选参窗口（用于无泄露选择 Ridge alpha）：inner_train <= 2012-03-31, inner_val = 2012-04-01 ~ 2012-06-30
    tr_df = train[train["dteday"] <= "2012-06-30"].reset_index(drop=True)
    va_df = train[train["dteday"] >= "2012-07-01"].reset_index(drop=True)
    in_tr_df = tr_df[tr_df["dteday"] <= "2012-03-31"].reset_index(drop=True)
    in_va_df = tr_df[tr_df["dteday"] >= "2012-04-01"].reset_index(drop=True)

    y_tr = tr_df["cnt"].to_numpy(dtype=float)
    y_va = va_df["cnt"].to_numpy(dtype=float)
    y_tr_log = np.log1p(y_tr)
    y_in_tr_log = np.log1p(in_tr_df["cnt"].to_numpy(dtype=float))
    y_in_va = in_va_df["cnt"].to_numpy(dtype=float)

    X_tr_num_raw = build_numeric_features(tr_df)
    X_va_num_raw = build_numeric_features(va_df)
    X_tr_num, X_va_num, _, _ = standardize_fit_transform(X_tr_num_raw, X_va_num_raw)
    X_in_tr_num, X_in_va_num, _, _ = standardize_fit_transform(
        build_numeric_features(in_tr_df), build_numeric_features(in_va_df)
    )

    X_tr_oh_raw = build_onehot_features(tr_df)
    X_va_oh_raw = build_onehot_features(va_df)
    X_tr_oh, X_va_oh, _, _ = standardize_fit_transform(X_tr_oh_raw, X_va_oh_raw)
    X_in_tr_oh, X_in_va_oh, _, _ = standardize_fit_transform(
        build_onehot_features(in_tr_df), build_onehot_features(in_va_df)
    )

    alpha_grid = [0.1, 1.0, 10.0, 50.0, 100.0, 300.0, 1000.0]
    results_table = {}

    for feat_name, Xtr, Xva, Xintr, Xinva in [
        ("numeric", X_tr_num, X_va_num, X_in_tr_num, X_in_va_num),
        ("onehot", X_tr_oh, X_va_oh, X_in_tr_oh, X_in_va_oh),
    ]:
        # (a) 目标 = cnt（最小二乘闭式解）
        ols_cnt = NumpyLinearRegressor(l2_alpha=0.0).fit_closed_form(Xtr, y_tr)
        pred_cnt = np.clip(ols_cnt.predict(Xva), 0.0, None)
        score_cnt = rmsle(y_va, pred_cnt)

        # (b) 目标 = log1p(cnt)（最小二乘闭式解）
        ols_log = NumpyLinearRegressor(l2_alpha=0.0).fit_closed_form(Xtr, y_tr_log)
        pred_log_cnt = np.expm1(np.clip(ols_log.predict(Xva), 0.0, None))
        score_log = rmsle(y_va, pred_log_cnt)

        # (c1) 固定正则基线 alpha=10.0（与 Q3 固定超参口径完全一致）
        ridge_a10 = NumpyLinearRegressor(l2_alpha=10.0).fit_closed_form(Xtr, y_tr_log)
        score_ridge_a10 = rmsle(y_va, np.expm1(np.clip(ridge_a10.predict(Xva), 0.0, None)))

        # (c2) 严格无泄露嵌套时间选参：仅在内部验证窗 (2012-04~06) 选最优 alpha，再用 <=06-30 重训评估 07~09
        nested_alpha, nested_in_score = None, float("inf")
        for alpha in alpha_grid:
            m_in = NumpyLinearRegressor(l2_alpha=alpha).fit_closed_form(Xintr, y_in_tr_log)
            s_in = rmsle(y_in_va, np.expm1(np.clip(m_in.predict(Xinva), 0.0, None)))
            if s_in < nested_in_score:
                nested_in_score = s_in
                nested_alpha = alpha
        ridge_nested = NumpyLinearRegressor(l2_alpha=nested_alpha).fit_closed_form(Xtr, y_tr_log)
        score_ridge_nested = rmsle(y_va, np.expm1(np.clip(ridge_nested.predict(Xva), 0.0, None)))

        # (c3) 外部验证集扫描参考（明确标注为验证集内调参参考，不作独立泛化成绩）
        scan_best_alpha, scan_best_score = None, float("inf")
        for alpha in alpha_grid:
            m_v = NumpyLinearRegressor(l2_alpha=alpha).fit_closed_form(Xtr, y_tr_log)
            s_v = rmsle(y_va, np.expm1(np.clip(m_v.predict(Xva), 0.0, None)))
            if s_v < scan_best_score:
                scan_best_score = s_v
                scan_best_alpha = alpha

        results_table[feat_name] = {
            "ols_target_cnt_rmsle": round(score_cnt, 5),
            "ols_target_log1p_rmsle": round(score_log, 5),
            "ridge_fixed_alpha10_rmsle": round(score_ridge_a10, 5),
            "ridge_nested_selected_alpha": nested_alpha,
            "ridge_nested_val_rmsle": round(score_ridge_nested, 5),
            "ridge_in_val_scan_alpha": scan_best_alpha,
            "ridge_in_val_scan_rmsle": round(scan_best_score, 5),
            "n_features": int(Xtr.shape[1]),
        }

    # 2. 梯度下降收敛性实验：学习率 & 特征标准化对比 + 闭式解一致性验证
    alpha_cmp = 10.0
    ridge_cf = NumpyLinearRegressor(l2_alpha=alpha_cmp).fit_closed_form(X_tr_oh, y_tr_log)

    gd_curves = {}
    for lr in [0.005, 0.02, 0.08, 0.25]:
        mdl = NumpyLinearRegressor(l2_alpha=alpha_cmp)
        hist = mdl.fit_minibatch_gd(X_tr_oh, y_tr_log, lr=lr, batch_size=256, epochs=120, seed=SEED)
        gd_curves[f"std_lr={lr}"] = hist

    gd_unstd_curves = {}
    for lr in [0.001, 0.005, 0.02]:
        mdl = NumpyLinearRegressor(l2_alpha=alpha_cmp)
        hist = mdl.fit_minibatch_gd(X_tr_num_raw, y_tr_log, lr=lr, batch_size=256, epochs=120, seed=SEED)
        gd_unstd_curves[f"raw_num_lr={lr}"] = hist
    mdl_std_num = NumpyLinearRegressor(l2_alpha=alpha_cmp)
    hist_std_num = mdl_std_num.fit_minibatch_gd(X_tr_num, y_tr_log, lr=0.05, batch_size=256, epochs=120, seed=SEED)

    Xb_oh = NumpyLinearRegressor._add_bias(X_tr_oh)
    rng = np.random.default_rng(SEED)
    n, d = Xb_oh.shape
    w_gd = np.zeros(d, dtype=float)
    for ep in range(250):
        lr_ep = 0.08 / (1.0 + 0.03 * ep)
        perm = rng.permutation(n)
        for st in range(0, n, 256):
            idx = perm[st : st + 256]
            xb, yb = Xb_oh[idx], y_tr_log[idx]
            grad = (xb.T @ (xb @ w_gd - yb)) / len(idx)
            reg_g = (alpha_cmp / n) * w_gd
            reg_g[0] = 0.0
            w_gd -= lr_ep * (grad + reg_g)

    ridge_gd_fixed = NumpyLinearRegressor(l2_alpha=alpha_cmp)
    ridge_gd_fixed.fit_minibatch_gd(X_tr_oh, y_tr_log, lr=0.05, batch_size=256, epochs=150, seed=SEED)

    diff_fixed_l2 = float(np.linalg.norm(ridge_gd_fixed.w - ridge_cf.w))
    diff_anneal_l2 = float(np.linalg.norm(w_gd - ridge_cf.w))
    w_norm = float(np.linalg.norm(ridge_cf.w))
    rel_diff_anneal = diff_anneal_l2 / w_norm

    gd_val_rmsle = rmsle(y_va, np.expm1(np.clip(ridge_gd_fixed.predict(X_va_oh), 0.0, None)))
    cf_val_rmsle = rmsle(y_va, np.expm1(np.clip(ridge_cf.predict(X_va_oh), 0.0, None)))

    # 绘图：梯度下降收敛曲线（学习率 + 标准化影响；对超出纵轴或提前终止的发散曲线在图中显式标注）
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    diverged_notes_a = []
    for label, hist in gd_curves.items():
        first_v = hist[0] if len(hist) > 0 else float("nan")
        if (not np.isfinite(hist[-1])) or (np.nanmin(hist) > 1.5):
            stop_ep = len(hist)
            diverged_notes_a.append(f"{label}: 第1轮={first_v:.3f}, 第{stop_ep}轮发散终止")
            ax.plot([], [], lw=1.8, ls=":", label=f"{label}（发散: E1={first_v:.2f}）")
        else:
            ax.plot(range(1, len(hist) + 1), hist, lw=1.8, label=label)
    cf_loss = 0.5 * float(np.mean((Xb_oh @ ridge_cf.w - y_tr_log) ** 2)) + 0.5 * (alpha_cmp / n) * float(np.sum(ridge_cf.w[1:] ** 2))
    ax.axhline(cf_loss, color="black", ls="--", lw=1.2, label=f"闭式解最优损失 ({cf_loss:.4f})")
    if diverged_notes_a:
        ax.text(
            0.98, 0.52, "发散曲线说明（超出纵轴）：\n" + "\n".join(diverged_notes_a),
            transform=ax.transAxes, ha="right", va="center", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff4e5", edgecolor="#d97706", alpha=0.92),
        )
    ax.set_title("(a) 标准化 One-Hot 特征下不同学习率收敛曲线")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("训练损失 (MSE/2 + L2)")
    ax.set_ylim(cf_loss * 0.9, 1.5)
    ax.legend(fontsize=8.3)

    ax = axes[1]
    ax.plot(range(1, len(hist_std_num) + 1), hist_std_num, lw=2.0, color="#2ca02c", label="标准化后数值特征 (lr=0.05)")
    diverged_notes_b = []
    for label, hist in gd_unstd_curves.items():
        clean_h = [v if np.isfinite(v) and v < 10 else np.nan for v in hist]
        if all(np.isnan(v) for v in clean_h):
            diverged_notes_b.append(f"{label}: 第1轮即超阈值(>1e12)发散终止")
            ax.plot([], [], lw=1.7, ls=":", color="#d62728", label=f"未标准化 ({label}, E1发散)")
        else:
            ax.plot(range(1, len(clean_h) + 1), clean_h, lw=1.7, ls="--", label=f"未标准化 ({label})")
    if diverged_notes_b:
        ax.text(
            0.98, 0.50, "未标准化发散说明：\n" + "\n".join(diverged_notes_b),
            transform=ax.transAxes, ha="right", va="center", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdecec", edgecolor="#dc2626", alpha=0.92),
        )
    ax.set_title("(b) 特征标准化对梯度下降收敛速度与稳定性的影响")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("训练损失 (MSE/2 + L2)")
    ax.set_ylim(0.4, 3.0)
    ax.legend(fontsize=8.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "q2_gd_convergence.png")
    plt.close()

    gd_diagnostics = {
        "cf_train_objective": round(cf_loss, 5),
        "std_lr_0.25_epoch1_loss": round(float(gd_curves["std_lr=0.25"][0]), 4),
        "std_lr_0.25_stop_epoch": int(len(gd_curves["std_lr=0.25"])),
        "raw_num_lr_0.02_stop_epoch": int(len(gd_unstd_curves["raw_num_lr=0.02"])),
        "raw_num_lr_0.02_diverged_nan": bool(not np.isfinite(gd_unstd_curves["raw_num_lr=0.02"][-1])),
    }

    q2_summary = {
        "val_split": "train <= 2012-06-30, val = 2012-07-01 ~ 2012-09-30",
        "nested_alpha_tuning_split": "inner_train <= 2012-03-31, inner_val = 2012-04-01 ~ 2012-06-30",
        "feature_and_target_comparison": results_table,
        "closed_form_vs_gd": {
            "l2_alpha": alpha_cmp,
            "cf_val_rmsle": round(cf_val_rmsle, 5),
            "gd_fixed_val_rmsle": round(gd_val_rmsle, 5),
            "param_l2_norm_cf": round(w_norm, 5),
            "param_diff_l2_fixed_gd": round(diff_fixed_l2, 5),
            "param_diff_l2_annealed_gd": round(diff_anneal_l2, 5),
            "param_rel_diff_annealed": round(rel_diff_anneal, 6),
        },
        "gd_convergence_diagnostics": gd_diagnostics,
    }
    update_summary("Q2_linear_numpy", q2_summary)

    print("\n=== [Q2] 纯 NumPy 线性回归实验结果 ===")
    for k, v in results_table.items():
        print(
            f"  特征={k:7s} ({v['n_features']}维) | cnt OLS={v['ols_target_cnt_rmsle']:.5f} | "
            f"log1p OLS={v['ols_target_log1p_rmsle']:.5f} | Ridge(fixed a=10)={v['ridge_fixed_alpha10_rmsle']:.5f} | "
            f"Ridge(nested a={v['ridge_nested_selected_alpha']})={v['ridge_nested_val_rmsle']:.5f} | "
            f"Ridge(in-val scan a={v['ridge_in_val_scan_alpha']})={v['ridge_in_val_scan_rmsle']:.5f}"
        )
    print(f"  闭式解 vs 退火GD 参数差 L2 范数: {diff_anneal_l2:.6f} (相对误差 {rel_diff_anneal:.6f}), 固定步长GD 参数差 L2: {diff_fixed_l2:.5f}")
    return q2_summary


if __name__ == "__main__":
    run_q2()
