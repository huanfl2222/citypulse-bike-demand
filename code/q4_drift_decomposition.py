"""Q4: 严格样本外变点检测与量化、受控漂移开关消融、目标分解经验偏置分析、超集集成与 K-means 日曲线聚类。"""
from typing import Dict, List, Optional

import config  # noqa: F401 - 优先设置单线程环境变量
from config import COMMUTE_PEAK_HOURS, FIG_DIR, N_JOBS, RAW_BASE_FEATURES, SEED, TEMPORAL_FOLDS, ensure_dirs

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import silhouette_score

from utils import (
    ENHANCED_FEATURE_COLS,
    TREE_FEATURE_COLS,
    build_enhanced_features,
    clean_datasets,
    deterministic_lgb,
    fit_stage1_additive,
    load_raw_data,
    predict_super_ensemble_log,
    prep_categorical_df,
    rmsle,
    setup_plot_style,
    update_summary,
)


def _lgb_default(**overrides):
    params = dict(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
    )
    params.update(overrides)
    return deterministic_lgb(**params)


def detect_changepoint(series: pd.Series, min_seg: int = 7) -> Dict:
    """结合 CUSUM 与最小二乘阶跃变点检验（SSE 最小化）检测均值变点。"""
    s = series.dropna()
    vals = s.to_numpy(dtype=float)
    dates = s.index.to_numpy()
    n = len(vals)
    tot_ss = float(np.sum((vals - vals.mean()) ** 2))

    cusum = np.cumsum(vals - vals.mean())
    cusum_peak_idx = int(np.argmax(np.abs(cusum)))
    cusum_date = str(dates[min(cusum_peak_idx + 1, n - 1)])

    r2_profile = []
    best = None
    for k in range(min_seg, n - min_seg):
        m1 = float(vals[:k].mean())
        m2 = float(vals[k:].mean())
        sse = float(np.sum((vals[:k] - m1) ** 2) + np.sum((vals[k:] - m2) ** 2))
        r2 = 1.0 - sse / (tot_ss + 1e-12)
        item = (str(dates[k]), r2, m1, m2, m2 - m1, float(np.exp(m2 - m1)))
        r2_profile.append((str(dates[k]), r2))
        if best is None or r2 > best[1]:
            best = item

    return {
        "cusum_date": cusum_date,
        "cusum_peak_stat": round(float(cusum[cusum_peak_idx]), 4),
        "sse_best_date": best[0],
        "sse_best_r2": round(best[1], 4),
        "pre_mean_log_resid": round(best[2], 4),
        "post_mean_log_resid": round(best[3], 4),
        "delta_log": round(best[4], 4),
        "multiplicative_factor": round(best[5], 4),
        "pct_change": round((best[5] - 1.0) * 100.0, 2),
        "cusum_series": cusum,
        "dates": dates,
        "r2_profile": r2_profile,
    }


def detect_drift_date_strict(
    df_avail: pd.DataFrame,
    fit_end: str = "2012-05-31",
    mon_start: str = "2012-06-01",
    min_seg: int = 7,
) -> Dict:
    """
    严格分离训练期与纯样本外监测期的变点检测器（零样本内/外混合，零验证集标签泄露）：
      - 基模型仅用 dteday <= fit_end 的历史数据拟合；
      - 残差监测仅在 dteday >= mon_start（严格晚于 fit_end 且 <= df_avail 最大日期）上计算；
      - 返回各子群/时段的 CUSUM 与 SSE 变点结果及监测窗口元信息。
    """
    pre_fit = df_avail[df_avail["dteday"] <= fit_end].reset_index(drop=True)
    mon_df = df_avail[df_avail["dteday"] >= mon_start].copy().reset_index(drop=True)
    assert len(pre_fit) > 0 and len(mon_df) > 0, "训练期或监测期为空！"
    assert pre_fit["dteday"].max() < mon_df["dteday"].min(), "训练期与监测期存在重叠！"

    for tgt in ["registered", "casual", "cnt"]:
        mdl = _lgb_default(n_estimators=300)
        mdl.fit(pre_fit[RAW_BASE_FEATURES], np.log1p(pre_fit[tgt]))
        mon_df[f"res_{tgt}"] = np.log1p(mon_df[tgt]) - mdl.predict(mon_df[RAW_BASE_FEATURES])

    is_wd = mon_df["workingday"] == 1
    is_peak = mon_df["is_commute_peak"] == 1
    is_mid = is_wd & mon_df["hr"].isin(range(10, 17))
    is_night = is_wd & mon_df["hr"].isin([0, 1, 2, 3, 4, 5, 6, 20, 21, 22, 23])

    cp_reg_all = detect_changepoint(mon_df.groupby("dteday")["res_registered"].mean(), min_seg=min_seg)
    cp_reg_peak = detect_changepoint(mon_df[is_peak].groupby("dteday")["res_registered"].mean(), min_seg=min_seg)
    cp_reg_mid = detect_changepoint(mon_df[is_mid].groupby("dteday")["res_registered"].mean(), min_seg=min_seg)
    cp_reg_night = detect_changepoint(mon_df[is_night].groupby("dteday")["res_registered"].mean(), min_seg=min_seg)
    cp_reg_wknd = detect_changepoint(mon_df[~is_wd].groupby("dteday")["res_registered"].mean(), min_seg=min_seg)
    cp_cas_all = detect_changepoint(mon_df.groupby("dteday")["res_casual"].mean(), min_seg=min_seg)
    cp_cnt_all = detect_changepoint(mon_df.groupby("dteday")["res_cnt"].mean(), min_seg=min_seg)

    return {
        "fit_end": fit_end,
        "monitor_start": str(mon_df["dteday"].min()),
        "monitor_end": str(mon_df["dteday"].max()),
        "estimated_drift_date": cp_reg_all["sse_best_date"],
        "mon_df": mon_df,
        "cp_reg_all": cp_reg_all,
        "cp_reg_peak": cp_reg_peak,
        "cp_reg_mid": cp_reg_mid,
        "cp_reg_night": cp_reg_night,
        "cp_reg_wknd": cp_reg_wknd,
        "cp_cas_all": cp_cas_all,
        "cp_cnt_all": cp_cnt_all,
    }


def _strip_series(cp: Dict) -> Dict:
    return {k: v for k, v in cp.items() if k not in ("cusum_series", "dates", "r2_profile")}


def fit_predict_post_drift_calibrated(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    target_col: str,
    drift_date: Optional[str],
    feature_cols: List[str],
    apply_calibration: bool = True,
    pre_model_only: bool = False,
) -> np.ndarray:
    """
    漂移后分组残差校准：
      - pre_model_only=True 时返回变点前基模型（< drift_date）的无偏移预测，作为隔离分组偏移净增量的中间对照；
      - apply_calibration=True 且 pre_model_only=False 时叠加变点后高峰/非高峰残差偏移。
    """
    mdl = _lgb_default()
    mdl.fit(tr[feature_cols], np.log1p(tr[target_col]))
    pred_va_log = mdl.predict(va[feature_cols])

    if (apply_calibration or pre_model_only) and drift_date is not None:
        post_tr = tr[tr["dteday"] >= drift_date]
        if len(post_tr) >= 120:
            pre_tr = tr[tr["dteday"] < drift_date]
            mdl_pre = _lgb_default()
            mdl_pre.fit(pre_tr[feature_cols], np.log1p(pre_tr[target_col]))
            pred_pre_va_log = mdl_pre.predict(va[feature_cols])
            if pre_model_only:
                pred_va_log = pred_pre_va_log
            else:
                post_resid = np.log1p(post_tr[target_col].to_numpy()) - mdl_pre.predict(post_tr[feature_cols])
                is_pk_tr = post_tr["is_commute_peak"].to_numpy() == 1
                is_pk_va = va["is_commute_peak"].to_numpy() == 1
                delta_pk = float(np.mean(post_resid[is_pk_tr])) if is_pk_tr.any() else 0.0
                delta_np = float(np.mean(post_resid[~is_pk_tr])) if (~is_pk_tr).any() else 0.0
                pred_va_log = pred_pre_va_log + np.where(is_pk_va, delta_pk, delta_np)

    return np.expm1(np.clip(pred_va_log, 0.0, None))


def run_q4() -> Dict:
    ensure_dirs()
    setup_plot_style()

    train_raw, test_raw = load_raw_data()
    train_c, test_c, _ = clean_datasets(train_raw, test_raw)
    df, _ = build_enhanced_features(train_c, test_c)

    # =========================================================================
    # Q4.1 严格样本外变点检测与影响量化（训练期 <= 2012-05-31，监测期 2012-06-01 起，零重叠！）
    #   (a) 全训练集诊断窗口（2012-06-01 ~ 2012-09-30）：用于 Q4.1 完整量化与最终测试期建模
    #   (b) 验证折前瞻检测窗口（2012-06-01 ~ 2012-08-31）：严格不碰 9 月标签，专供 9 月验证折使用
    # =========================================================================
    det_full = detect_drift_date_strict(df, fit_end="2012-05-31", mon_start="2012-06-01")
    det_pre_sep = detect_drift_date_strict(
        df[df["dteday"] <= "2012-08-31"].reset_index(drop=True),
        fit_end="2012-05-31",
        mon_start="2012-06-01",
    )
    det_pre_midsep = detect_drift_date_strict(
        df[df["dteday"] <= "2012-09-09"].reset_index(drop=True),
        fit_end="2012-05-31",
        mon_start="2012-06-01",
    )

    detected_drift_date_full = det_full["estimated_drift_date"]
    mon_df = det_full["mon_df"]
    cp_reg_all = det_full["cp_reg_all"]
    cp_reg_peak = det_full["cp_reg_peak"]
    cp_reg_mid = det_full["cp_reg_mid"]
    cp_reg_night = det_full["cp_reg_night"]
    cp_reg_wknd = det_full["cp_reg_wknd"]
    cp_cas_all = det_full["cp_cas_all"]
    cp_cnt_all = det_full["cp_cnt_all"]

    is_wd = mon_df["workingday"] == 1
    is_peak = mon_df["is_commute_peak"] == 1
    pre_m = mon_df["dteday"] < detected_drift_date_full
    post_m = mon_df["dteday"] >= detected_drift_date_full
    hr_shift_wd, hr_shift_wknd = [], []
    for h in range(24):
        m1 = pre_m & is_wd & (mon_df["hr"] == h)
        m2 = post_m & is_wd & (mon_df["hr"] == h)
        hr_shift_wd.append(float(np.exp(mon_df.loc[m2, "res_registered"].mean() - mon_df.loc[m1, "res_registered"].mean()) - 1.0) * 100.0)
        w1 = pre_m & (~is_wd) & (mon_df["hr"] == h)
        w2 = post_m & (~is_wd) & (mon_df["hr"] == h)
        hr_shift_wknd.append(float(np.exp(mon_df.loc[w2, "res_registered"].mean() - mon_df.loc[w1, "res_registered"].mean()) - 1.0) * 100.0)

    # 绘图 Q4.1: 漂移诊断四联图（纯样本外 2012-06~09 残差）
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    daily_mon = mon_df.groupby("dteday")[["res_registered", "res_casual"]].mean()
    daily_mon_dt = pd.to_datetime(daily_mon.index)
    daily_pk = mon_df[is_peak].groupby("dteday")["res_registered"].mean()
    daily_pk_dt = pd.to_datetime(daily_pk.index)

    ax = axes[0, 0]
    ax.plot(daily_mon_dt, daily_mon["res_registered"].rolling(7, min_periods=1).mean(), lw=2.2, color="#1f77b4", label="registered 全体 (7日滑窗)")
    ax.plot(daily_pk_dt, daily_pk.rolling(5, min_periods=1).mean(), lw=2.2, color="#d62728", label="registered 工作日高峰 (5工作日滑窗)")
    ax.plot(daily_mon_dt, daily_mon["res_casual"].rolling(7, min_periods=1).mean(), lw=1.8, ls="--", color="#2ca02c", label="casual 全体 (7日滑窗)")
    ax.axvline(pd.Timestamp(detected_drift_date_full), color="black", ls=":", lw=1.6, label=f"检测变点 {detected_drift_date_full}")
    ax.axhline(0.0, color="gray", lw=0.9)
    ax.set_title("(a) 2012-06~09 纯样本外残差滑窗趋势（基模型<=05-31）")
    ax.set_ylabel("log1p 样本外残差")
    ax.legend(fontsize=8.5)

    ax = axes[0, 1]
    ax.plot(pd.to_datetime(cp_reg_all["dates"]), cp_reg_all["cusum_series"], lw=2.0, color="#1f77b4", label=f"registered 全体 (变点={cp_reg_all['cusum_date']})")
    ax.plot(pd.to_datetime(cp_reg_peak["dates"]), cp_reg_peak["cusum_series"], lw=2.2, color="#d62728", label=f"工作日高峰 (变点={cp_reg_peak['cusum_date']})")
    ax.plot(pd.to_datetime(cp_cas_all["dates"]), cp_cas_all["cusum_series"], lw=1.6, ls="--", color="#2ca02c", label="casual（无显著单向漂移）")
    ax.axvline(pd.Timestamp(detected_drift_date_full), color="black", ls=":", lw=1.5)
    ax.set_title("(b) 累积和 CUSUM 变点检测曲线（纯样本外）")
    ax.set_ylabel("累积和 S_t")
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    r2_dates = pd.to_datetime([x[0] for x in cp_reg_peak["r2_profile"]])
    r2_vals_pk = [x[1] for x in cp_reg_peak["r2_profile"]]
    r2_dates_all = pd.to_datetime([x[0] for x in cp_reg_all["r2_profile"]])
    r2_vals_all = [x[1] for x in cp_reg_all["r2_profile"]]
    ax.plot(r2_dates, r2_vals_pk, lw=2.2, color="#d62728", label=f"工作日高峰阶跃 R² (峰值 {cp_reg_peak['sse_best_date']}, R²={cp_reg_peak['sse_best_r2']:.3f})")
    ax.plot(r2_dates_all, r2_vals_all, lw=2.0, color="#1f77b4", label=f"会员全体阶跃 R² (峰值 {cp_reg_all['sse_best_date']}, R²={cp_reg_all['sse_best_r2']:.3f})")
    ax.set_title("(c) 候选变点日期的阶跃拟合解释方差 (R²)")
    ax.set_ylabel("阶跃模型 R²")
    ax.legend(fontsize=8.5)

    for dt_ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        dt_ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        dt_ax.xaxis.set_major_locator(mdates.DayLocator(interval=15))
        dt_ax.tick_params(axis="x", rotation=20)

    ax = axes[1, 1]
    hrs = np.arange(24)
    bar_colors = ["#d62728" if h in COMMUTE_PEAK_HOURS else "#1f77b4" for h in hrs]
    ax.bar(hrs - 0.18, hr_shift_wd, width=0.36, color=bar_colors, alpha=0.85, label="工作日（红=通勤高峰7-9/17-19）")
    ax.bar(hrs + 0.18, hr_shift_wknd, width=0.36, color="#7f7f7f", alpha=0.55, label="非工作日")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("小时 (hr)")
    ax.set_ylabel("漂移后相对变化幅度 (%)")
    ax.set_title(f"(d) registered 分时段变化幅度（06-01~09-30 窗，>= {detected_drift_date_full} vs 之前）")
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "q4_drift_changepoint.png")
    plt.close()

    # =========================================================================
    # Q4.2 应对漂移的建模方案对比 & 受控开关消融 & Q4.3 目标分解
    # 严格杜绝验证标签泄露：每折仅用训练截止日前检测出的 fold_drift_date！
    # =========================================================================
    fold_drift_map: Dict[str, Optional[str]] = {
        "Fold1_2012Q1_2": None,
        "Fold2_2012Mid": None,
        "Fold3_2012Late": None,
        "PostDrift_ValSep": det_pre_sep["estimated_drift_date"],          # 仅用 <= 2012-08-31 检测
        "PostDrift_ValMidLateSep": det_pre_midsep["estimated_drift_date"], # 仅用 <= 2012-09-09 检测
    }

    post_drift_splits = [
        {"name": "PostDrift_ValSep", "train_end": "2012-08-31", "val_start": "2012-09-01", "val_end": "2012-09-30"},
        {"name": "PostDrift_ValMidLateSep", "train_end": "2012-09-09", "val_start": "2012-09-10", "val_end": "2012-09-30"},
    ]

    def eval_splits(splits: List[Dict], fn) -> Dict:
        scores = []
        for sp in splits:
            tr = df[df["dteday"] <= sp["train_end"]].reset_index(drop=True)
            va = df[(df["dteday"] >= sp["val_start"]) & (df["dteday"] <= sp["val_end"])].reset_index(drop=True)
            f_drift = fold_drift_map.get(sp["name"], None)
            pred = fn(tr, va, f_drift)
            scores.append({
                "split": sp["name"],
                "rmsle": round(rmsle(va["cnt"].to_numpy(), pred), 5),
                "drift_date_in_fold": f_drift,
            })
        return {"mean_rmsle": round(float(np.mean([s["rmsle"] for s in scores])), 5), "details": scores}

    def eval_post_drift(fn) -> Dict:
        """以整月 2012-09（ValSep）为主指标，9-10~30（ValMidLateSep）为补充敏感性参考（不取重叠平均）。"""
        res = {}
        for sp in post_drift_splits:
            tr = df[df["dteday"] <= sp["train_end"]].reset_index(drop=True)
            va = df[(df["dteday"] >= sp["val_start"]) & (df["dteday"] <= sp["val_end"])].reset_index(drop=True)
            f_drift = fold_drift_map[sp["name"]]
            pred = fn(tr, va, f_drift)
            res[sp["name"]] = {
                "rmsle": round(rmsle(va["cnt"].to_numpy(), pred), 5),
                "n_val": int(len(va)),
                "drift_date_in_fold": f_drift,
            }
        return {
            "primary_val_sep_rmsle": res["PostDrift_ValSep"]["rmsle"],
            "supp_val_mid_late_sep_rmsle": res["PostDrift_ValMidLateSep"]["rmsle"],
            "details": res,
        }

    def strat_baseline_cnt(tr: pd.DataFrame, va: pd.DataFrame, f_drift: Optional[str]) -> np.ndarray:
        mdl = _lgb_default().fit(tr[TREE_FEATURE_COLS], np.log1p(tr["cnt"]))
        return np.expm1(np.clip(mdl.predict(va[TREE_FEATURE_COLS]), 0.0, None))

    def strat_time_weight_cnt(tr: pd.DataFrame, va: pd.DataFrame, f_drift: Optional[str], half_life: float = 180.0) -> np.ndarray:
        age = tr["days_since_start"].max() - tr["days_since_start"].to_numpy()
        weights = np.exp(-np.log(2.0) * age / half_life)
        mdl = _lgb_default().fit(tr[TREE_FEATURE_COLS], np.log1p(tr["cnt"]), sample_weight=weights)
        return np.expm1(np.clip(mdl.predict(va[TREE_FEATURE_COLS]), 0.0, None))

    def strat_drift_indicator_cnt(tr: pd.DataFrame, va: pd.DataFrame, f_drift: Optional[str]) -> np.ndarray:
        tr_c, va_c = tr.copy(), va.copy()
        if f_drift is not None:
            tr_c["is_post_drift"] = (tr_c["dteday"] >= f_drift).astype(int)
            va_c["is_post_drift"] = (va_c["dteday"] >= f_drift).astype(int)
        else:
            tr_c["is_post_drift"] = 0
            va_c["is_post_drift"] = 0
        tr_c["post_drift_x_peak"] = tr_c["is_post_drift"] * tr_c["is_commute_peak"]
        va_c["post_drift_x_peak"] = va_c["is_post_drift"] * va_c["is_commute_peak"]
        cols = TREE_FEATURE_COLS + ["is_post_drift", "post_drift_x_peak"]
        mdl = _lgb_default().fit(tr_c[cols], np.log1p(tr_c["cnt"]))
        return np.expm1(np.clip(mdl.predict(va_c[cols]), 0.0, None))

    def strat_post_calib_cnt(tr: pd.DataFrame, va: pd.DataFrame, f_drift: Optional[str]) -> np.ndarray:
        return fit_predict_post_drift_calibrated(tr, va, "cnt", f_drift, TREE_FEATURE_COLS, apply_calibration=True)

    def strat_decomp_raw(tr: pd.DataFrame, va: pd.DataFrame, f_drift: Optional[str]) -> np.ndarray:
        m_c = _lgb_default().fit(tr[TREE_FEATURE_COLS], np.log1p(tr["casual"]))
        m_r = _lgb_default().fit(tr[TREE_FEATURE_COLS], np.log1p(tr["registered"]))
        p_c = np.expm1(np.clip(m_c.predict(va[TREE_FEATURE_COLS]), 0.0, None))
        p_r = np.expm1(np.clip(m_r.predict(va[TREE_FEATURE_COLS]), 0.0, None))
        return p_c + p_r

    def strat_decomp_bias_calib(tr: pd.DataFrame, va: pd.DataFrame, f_drift: Optional[str]) -> np.ndarray:
        cut = int(len(tr) * 0.85)
        tr_in, cal_in = tr.iloc[:cut], tr.iloc[cut:]
        mc_in = _lgb_default().fit(tr_in[TREE_FEATURE_COLS], np.log1p(tr_in["casual"]))
        mr_in = _lgb_default().fit(tr_in[TREE_FEATURE_COLS], np.log1p(tr_in["registered"]))
        pc_cal = np.expm1(np.clip(mc_in.predict(cal_in[TREE_FEATURE_COLS]), 0.0, None))
        pr_cal = np.expm1(np.clip(mr_in.predict(cal_in[TREE_FEATURE_COLS]), 0.0, None))
        emp_shift = float(np.clip(np.mean(np.log1p(cal_in["cnt"].to_numpy()) - np.log1p(pc_cal + pr_cal)), -0.05, 0.08))

        m_c = _lgb_default().fit(tr[TREE_FEATURE_COLS], np.log1p(tr["casual"]))
        m_r = _lgb_default().fit(tr[TREE_FEATURE_COLS], np.log1p(tr["registered"]))
        p_c = np.expm1(np.clip(m_c.predict(va[TREE_FEATURE_COLS]), 0.0, None))
        p_r = np.expm1(np.clip(m_r.predict(va[TREE_FEATURE_COLS]), 0.0, None))
        return np.expm1(np.clip(np.log1p(p_c + p_r) + emp_shift, 0.0, None))

    def _hybrid_single_hub_cat(tr: pd.DataFrame, va: pd.DataFrame, f_drift: Optional[str], enable_drift: bool) -> np.ndarray:
        has_post = bool(enable_drift and (f_drift is not None) and int((tr["dteday"] >= f_drift).sum()) >= 120)
        y_tr, b_tr, b_va, _ = fit_stage1_additive(tr, va, "cnt", f_drift, use_drift=has_post)
        mdl = deterministic_lgb(
            objective="huber", alpha=0.55, n_estimators=600, learning_rate=0.035, num_leaves=31,
            min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=0.2, reg_lambda=1.5, cat_smooth=20.0, random_state=SEED,
        )
        mdl.fit(prep_categorical_df(tr), y_tr - b_tr)
        return np.expm1(np.clip(b_va + mdl.predict(prep_categorical_df(va)), 0.0, None))

    def strat_hybrid_single_hub_cat(tr: pd.DataFrame, va: pd.DataFrame, f_drift: Optional[str]) -> np.ndarray:
        return _hybrid_single_hub_cat(tr, va, f_drift, enable_drift=True)

    def strat_hybrid_super_ensemble(tr: pd.DataFrame, va: pd.DataFrame, f_drift: Optional[str]) -> np.ndarray:
        p_log, _ = predict_super_ensemble_log(tr, va, drift_date=f_drift, enable_drift=(f_drift is not None))
        return np.expm1(p_log)

    strategies = {
        "1_Direct_cnt_Baseline": strat_baseline_cnt,
        "2_Direct_cnt_TimeWeight(180d)": strat_time_weight_cnt,
        "3_Direct_cnt_DriftIndicator": strat_drift_indicator_cnt,
        "4_Direct_cnt_PostDriftCalib": strat_post_calib_cnt,
        "5_Decomp_Casual+Reg_Raw": strat_decomp_raw,
        "6_Decomp_Casual+Reg_BiasCalib": strat_decomp_bias_calib,
        "7_Hybrid_Additive+HuberCat_90fe": strat_hybrid_single_hub_cat,
        "8_Hybrid_SuperEnsemble_7Models": strat_hybrid_super_ensemble,
    }

    q3_cv_comparison = {}
    post_drift_comparison = {}
    for name, fn in strategies.items():
        q3_cv_comparison[name] = eval_splits(TEMPORAL_FOLDS, fn)
        post_drift_comparison[name] = eval_post_drift(fn)

    # 同步计算 6–9 月原始小时均值变化（与相对基模型对数残差变化明确区分）
    pk_cut = cp_reg_peak["sse_best_date"]
    raw_pre_all = float(mon_df.loc[mon_df["dteday"] < detected_drift_date_full, "registered"].mean())
    raw_post_all = float(mon_df.loc[mon_df["dteday"] >= detected_drift_date_full, "registered"].mean())
    raw_pre_pk = float(mon_df.loc[is_peak & (mon_df["dteday"] < pk_cut), "registered"].mean())
    raw_post_pk = float(mon_df.loc[is_peak & (mon_df["dteday"] >= pk_cut), "registered"].mean())
    raw_mean_comparison_06_09 = {
        "registered_all": {
            "cutpoint": detected_drift_date_full,
            "pre_raw_hourly_mean": round(raw_pre_all, 2),
            "post_raw_hourly_mean": round(raw_post_all, 2),
            "raw_pct_change": round((raw_post_all / raw_pre_all - 1.0) * 100.0, 2),
        },
        "registered_wd_peak": {
            "cutpoint": pk_cut,
            "pre_raw_hourly_mean": round(raw_pre_pk, 2),
            "post_raw_hourly_mean": round(raw_post_pk, 2),
            "raw_pct_change": round((raw_post_pk / raw_pre_pk - 1.0) * 100.0, 2),
        },
    }
    # 记录全窗口会员全体 R² 前两名候选日期，展示 08-11 与 08-10 非常接近
    top2_r2_reg_all = sorted(cp_reg_all["r2_profile"], key=lambda x: x[1], reverse=True)[:2]
    top2_r2_reg_all = [{"date": d, "r2": round(float(v), 4)} for d, v in top2_r2_reg_all]

    # 受控漂移开关消融（同模型、同特征、同超参，仅开关漂移模块；方案 4 显式拆出变点前同基模型中间对照）
    strat_post_calib_pre_only = lambda tr, va, fd: fit_predict_post_drift_calibrated(
        tr, va, "cnt", fd, TREE_FEATURE_COLS, apply_calibration=False, pre_model_only=True
    )
    controlled_drift_ablation = {
        "Baseline_LGBM_38fe": {
            "drift_off_train_full": post_drift_comparison["1_Direct_cnt_Baseline"],
            "drift_indicator_on": post_drift_comparison["3_Direct_cnt_DriftIndicator"],
            "pre_drift_base_only_no_offset": eval_post_drift(strat_post_calib_pre_only),
            "post_resid_calib_on": post_drift_comparison["4_Direct_cnt_PostDriftCalib"],
        },
        "Hybrid_HuberCat_90fe": {
            "drift_off": eval_post_drift(lambda tr, va, fd: _hybrid_single_hub_cat(tr, va, fd, enable_drift=False)),
            "drift_on": post_drift_comparison["7_Hybrid_Additive+HuberCat_90fe"],
        },
        "SuperEnsemble_7Models_90fe": {
            "drift_off": eval_post_drift(lambda tr, va, fd: np.expm1(predict_super_ensemble_log(tr, va, drift_date=fd, enable_drift=False)[0])),
            "drift_on": post_drift_comparison["8_Hybrid_SuperEnsemble_7Models"],
        },
    }

    # 目标分解在 2012-07~09 实验中的经验平均对数偏差（+ 数学反例核验）
    tr_sep = df[df["dteday"] <= "2012-06-30"].reset_index(drop=True)
    va_sep = df[df["dteday"] >= "2012-07-01"].reset_index(drop=True)
    p_direct = strat_baseline_cnt(tr_sep, va_sep, None)
    p_decomp = strat_decomp_raw(tr_sep, va_sep, None)
    decomp_bias_evidence = {
        "window": "train <= 2012-06-30, eval = 2012-07-01 ~ 2012-09-30",
        "mean_log_bias_direct_cnt": round(float(np.mean(np.log1p(p_direct) - np.log1p(va_sep["cnt"]))), 5),
        "mean_log_bias_decomp_raw": round(float(np.mean(np.log1p(p_decomp) - np.log1p(va_sep["cnt"]))), 5),
        "decomp_minus_direct_mean_log": round(float(np.mean(np.log1p(p_decomp) - np.log1p(p_direct))), 5),
        "non_convex_counterexample": {
            "setup": "P(c=0,r=0)=0.5, P(c=3,r=3)=0.5",
            "separate_sum_pred": 2.0,
            "direct_cnt_pred": round(float(np.sqrt(7.0) - 1.0), 5),
        },
    }

    # 绘图 Q4.2 & Q4.3 策略与调优对比图（右图严格以整月 2012-09 为主指标，不再用重叠窗口均值）
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))
    labels_short = [
        "基线\n直接cnt",
        "时间加权\n(180d)",
        "漂移指示\n特征",
        "漂移残差\n校准",
        "分解相加\n(原始)",
        "分解相加\n(偏置校准)",
        "加性+Huber\n(90维增强)",
        "加性+7模型\n超集集成",
    ]
    vals_q3 = [q3_cv_comparison[k]["mean_rmsle"] for k in strategies]
    vals_sep = [post_drift_comparison[k]["primary_val_sep_rmsle"] for k in strategies]

    for ax, vals, title in [
        (axes[0], vals_q3, "(a) Q3 三折 3 个月前滚验证集 RMSLE（跨季外推，未含 8 月漂移）"),
        (axes[1], vals_sep, "(b) 漂移后整月前瞻验证集 RMSLE（ValSep: 2012-09，折内检出变点）"),
    ]:
        best_idx = int(np.argmin(vals))
        bar_cols = ["#1b7837" if i == best_idx else ("#2ca02c" if i >= 6 else ("#ff7f0e" if i >= 4 else "#1f77b4")) for i in range(len(vals))]
        bars = ax.bar(range(len(vals)), vals, color=bar_cols, width=0.62)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.2)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels_short, fontsize=8)
        ax.set_ylabel("RMSLE（越低越好）")
        ax.set_title(title)
        ax.set_ylim(min(vals) * 0.85, max(vals) * 1.12)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "q4_strategies_and_decomposition.png")
    plt.close()

    # =========================================================================
    # Q4.4 K-means 24 小时日需求曲线聚类与特征可用性验证
    # =========================================================================
    piv = df.pivot_table(index="dteday", columns="hr", values="cnt")
    full_days = piv.dropna().copy()
    day_totals = full_days.sum(axis=1)
    shape_mat = full_days.div(day_totals, axis=0).to_numpy(dtype=float)

    sil_scores = {}
    for k in [2, 3, 4, 5]:
        km_tmp = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(shape_mat)
        sil_scores[f"K={k}"] = round(float(silhouette_score(shape_mat, km_tmp.labels_)), 4)

    K_OPT = 3
    km = KMeans(n_clusters=K_OPT, n_init=30, random_state=SEED).fit(shape_mat)
    day_meta = df.groupby("dteday").agg(
        workingday=("workingday", "first"),
        holiday=("holiday", "first"),
        weekday=("weekday", "first"),
        mnth=("mnth", "first"),
        day_temp_mean=("temp", "mean"),
        day_hum_mean=("hum", "mean"),
        day_wind_max=("windspeed", "max"),
        day_rain_hrs=("bad_weather", "sum"),
        cnt_sum=("cnt", "sum"),
    ).loc[full_days.index].copy()
    day_meta["cluster"] = km.labels_

    cluster_profiles = {}
    for c in range(K_OPT):
        sub_c = day_meta[day_meta["cluster"] == c]
        centroid = km.cluster_centers_[c]
        cluster_profiles[f"cluster_{c}"] = {
            "n_days": int(len(sub_c)),
            "workingday_ratio": round(float(sub_c["workingday"].mean()), 3),
            "holiday_ratio": round(float(sub_c["holiday"].mean()), 3),
            "mean_daily_cnt": round(float(sub_c["cnt_sum"].mean()), 1),
            "peak_hour": int(np.argmax(centroid)),
            "mean_rain_hrs": round(float(sub_c["day_rain_hrs"].mean()), 2),
        }

    wd_cluster = int(day_meta.groupby("cluster")["workingday"].mean().idxmax())
    wknd_cluster = int(day_meta.groupby("cluster")["workingday"].mean().idxmin())
    weekend_like_workdays = day_meta[(day_meta["workingday"] == 1) & (day_meta["cluster"] == wknd_cluster)].index.tolist()
    workday_like_holidays = day_meta[(day_meta["workingday"] == 0) & (day_meta["cluster"] == wd_cluster)].index.tolist()

    day_clf_cols = ["workingday", "holiday", "weekday", "mnth", "day_temp_mean", "day_hum_mean", "day_wind_max", "day_rain_hrs"]

    def fp_with_predicted_cluster_probs(tr: pd.DataFrame, va: pd.DataFrame, f_drift: Optional[str]) -> np.ndarray:
        """
        采用按天 5 折交叉拟合（out-of-fold）生成训练集软聚类概率，彻底消除辅助分类器在训练日上的样本内记忆：
          - 在完整训练日上用 KMeans 得到簇标签；
          - 训练日按日期分成 5 折，每折仅用其余 4/5 完整日拟合 RandomForestClassifier 预测本折日期概率；
          - 非完整训练日与验证集 va 由全部完整训练日拟合的分类器预测概率。
        """
        tr_piv = tr.pivot_table(index="dteday", columns="hr", values="cnt").dropna()
        tr_shapes = tr_piv.div(tr_piv.sum(axis=1), axis=0).to_numpy(dtype=float)
        km_fold = KMeans(n_clusters=K_OPT, n_init=20, random_state=SEED).fit(tr_shapes)

        tr_day_full = tr.groupby("dteday")[day_clf_cols].first().loc[tr_piv.index]
        y_cluster = km_fold.labels_

        # 按天 5 折交叉拟合生成完整训练日的严格样本外软聚类概率
        full_dates = tr_piv.index.to_numpy()
        day_folds = np.array([i % 5 for i in range(len(full_dates))])
        oof_probs_arr = np.zeros((len(full_dates), K_OPT), dtype=float)
        for k in range(5):
            m_tr = day_folds != k
            m_va = day_folds == k
            clf_k = RandomForestClassifier(n_estimators=150, max_depth=8, n_jobs=N_JOBS, random_state=SEED + k)
            clf_k.fit(tr_day_full.iloc[m_tr], y_cluster[m_tr])
            oof_probs_arr[m_va] = clf_k.predict_proba(tr_day_full.iloc[m_va])

        # 全量完整训练日分类器仅用于预测非完整训练日与外层验证集 va
        clf_all = RandomForestClassifier(n_estimators=150, max_depth=8, n_jobs=N_JOBS, random_state=SEED)
        clf_all.fit(tr_day_full, y_cluster)

        tr_all_day = tr.groupby("dteday")[day_clf_cols].first()
        va_all_day = va.groupby("dteday")[day_clf_cols].first()

        tr_probs = pd.DataFrame(
            clf_all.predict_proba(tr_all_day),
            index=tr_all_day.index,
            columns=[f"day_cluster_p{i}" for i in range(K_OPT)],
        )
        # 用严格样本外 OOF 概率覆盖全部完整训练日
        tr_probs.loc[tr_piv.index] = oof_probs_arr

        va_probs = pd.DataFrame(
            clf_all.predict_proba(va_all_day),
            index=va_all_day.index,
            columns=[f"day_cluster_p{i}" for i in range(K_OPT)],
        )
        tr_aug = tr.merge(tr_probs, on="dteday", how="left")
        va_aug = va.merge(va_probs, on="dteday", how="left")
        aug_cols = TREE_FEATURE_COLS + [f"day_cluster_p{i}" for i in range(K_OPT)]
        mdl = _lgb_default().fit(tr_aug[aug_cols], np.log1p(tr_aug["cnt"]))
        return np.expm1(np.clip(mdl.predict(va_aug[aug_cols]), 0.0, None))

    cluster_feat_cv = eval_splits(TEMPORAL_FOLDS, fp_with_predicted_cluster_probs)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    for c in range(K_OPT):
        prof = cluster_profiles[f"cluster_{c}"]
        ax.plot(
            range(24),
            km.cluster_centers_[c] * 100.0,
            marker="o",
            ms=4,
            lw=2.3,
            label=f"Cluster {c} (n={prof['n_days']}天, 工作日占比={prof['workingday_ratio']:.0%})",
        )
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("小时 (hr)")
    ax.set_ylabel("占全天租车量比例 (%)")
    ax.set_title("(a) K-means (K=3) 24 小时日需求曲线聚类质心")
    ax.legend()

    ax = axes[1]
    ct = pd.crosstab(day_meta["weekday"], day_meta["cluster"], normalize="index") * 100.0
    bottom = np.zeros(len(ct))
    wd_names = ["周日", "周一", "周二", "周三", "周四", "周五", "周六"]
    for c in range(K_OPT):
        ax.bar(range(len(ct)), ct[c].to_numpy(), bottom=bottom, label=f"Cluster {c}")
        bottom += ct[c].to_numpy()
    ax.set_xticks(range(7))
    ax.set_xticklabels(wd_names)
    ax.set_ylabel("各聚类占比 (%)")
    ax.set_title("(b) 不同星期几对应的日需求曲线聚类分布")
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "q4_kmeans_daily_curves.png")
    plt.close()

    q4_summary = {
        "changepoint_detection": {
            "protocol": "基模型仅用 <= 2012-05-31 拟合，监测残差严格从 2012-06-01 起纯样本外计算（训练/监测零重叠）",
            "full_train_window_2012_06_09": {
                "fit_end": det_full["fit_end"],
                "monitor_window": f"{det_full['monitor_start']} ~ {det_full['monitor_end']}",
                "estimated_drift_date": detected_drift_date_full,
                "top2_r2_dates_registered_all": top2_r2_reg_all,
                "raw_hourly_mean_comparison": raw_mean_comparison_06_09,
                "registered_all": _strip_series(cp_reg_all),
                "registered_wd_peak": _strip_series(cp_reg_peak),
                "registered_wd_midday": _strip_series(cp_reg_mid),
                "registered_wd_night": _strip_series(cp_reg_night),
                "registered_weekend": _strip_series(cp_reg_wknd),
                "casual_all": _strip_series(cp_cas_all),
                "cnt_all": _strip_series(cp_cnt_all),
            },
            "pre_sep_strict_window_2012_06_08": {
                "fit_end": det_pre_sep["fit_end"],
                "monitor_window": f"{det_pre_sep['monitor_start']} ~ {det_pre_sep['monitor_end']}",
                "estimated_drift_date": det_pre_sep["estimated_drift_date"],
                "registered_all": _strip_series(det_pre_sep["cp_reg_all"]),
                "registered_wd_peak": _strip_series(det_pre_sep["cp_reg_peak"]),
                "casual_all": _strip_series(det_pre_sep["cp_cas_all"]),
            },
            "pre_midsep_strict_window_2012_06_0909": {
                "monitor_window": f"{det_pre_midsep['monitor_start']} ~ {det_pre_midsep['monitor_end']}",
                "estimated_drift_date": det_pre_midsep["estimated_drift_date"],
            },
            "estimated_drift_date": detected_drift_date_full,
        },
        "drift_and_decomposition_q3_cv": q3_cv_comparison,
        "drift_and_decomposition_post_drift_val": post_drift_comparison,
        "controlled_drift_switch_ablation": controlled_drift_ablation,
        "decomposition_empirical_bias_2012_07_09": decomp_bias_evidence,
        "kmeans_daily_clustering": {
            "silhouette_scores": sil_scores,
            "K_selected": K_OPT,
            "cluster_profiles": cluster_profiles,
            "weekend_like_workdays_sample": weekend_like_workdays[:10],
            "workday_like_nonworkdays_sample": workday_like_holidays[:10],
            "leak_free_cross_fitted_cluster_probs_q3_cv": cluster_feat_cv,
        },
    }
    update_summary("Q4_drift_and_decomposition", q4_summary)

    print("\n=== [Q4] 严格样本外变点检测、受控漂移消融与目标分解 ===")
    print(f"  全训练窗 (OOS 06-01~09-30) 变点: {detected_drift_date_full} | registered全体 {cp_reg_all['pct_change']:+.2f}% (R²={cp_reg_all['sse_best_r2']:.4f}), 工作日高峰 {cp_reg_peak['sse_best_date']} {cp_reg_peak['pct_change']:+.2f}% (R²={cp_reg_peak['sse_best_r2']:.4f})")
    print(f"  严格9月前窗 (OOS 06-01~08-31) 变点: {det_pre_sep['estimated_drift_date']} | registered全体 {det_pre_sep['cp_reg_all']['pct_change']:+.2f}% (R²={det_pre_sep['cp_reg_all']['sse_best_r2']:.4f}), 工作日高峰 {det_pre_sep['cp_reg_peak']['sse_best_date']} {det_pre_sep['cp_reg_peak']['pct_change']:+.2f}%")
    print("  策略对比 [Q3 3折均值 | 主指标 ValSep(整月9月) | 补充 ValMidLateSep]:")
    for k in strategies:
        print(f"    {k:34s}: Q3={q3_cv_comparison[k]['mean_rmsle']:.5f} | ValSep={post_drift_comparison[k]['primary_val_sep_rmsle']:.5f} | MidLateSep={post_drift_comparison[k]['supp_val_mid_late_sep_rmsle']:.5f}")
    ab_se = controlled_drift_ablation["SuperEnsemble_7Models_90fe"]
    ab_hb = controlled_drift_ablation["Hybrid_HuberCat_90fe"]
    print(f"  [受控漂移开关消融 ValSep] HuberCat: OFF={ab_hb['drift_off']['primary_val_sep_rmsle']:.5f} -> ON={ab_hb['drift_on']['primary_val_sep_rmsle']:.5f} | SuperEns: OFF={ab_se['drift_off']['primary_val_sep_rmsle']:.5f} -> ON={ab_se['drift_on']['primary_val_sep_rmsle']:.5f}")
    return q4_summary


if __name__ == "__main__":
    run_q4()
