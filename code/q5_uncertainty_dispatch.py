"""Q5: 残差中心化局部尺度共形预测（严格固定模型 Split CQR 与重训近似对照）、统一口径极端天气诊断与报童 Q75 调度。"""
from typing import Dict, Optional, Tuple

import config  # noqa: F401 - 优先设置单线程环境变量
from config import FIG_DIR, SEED, SUBMISSION_PATH, SUBMISSION_Q5_PATH, ensure_dirs

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from q4_drift_decomposition import detect_drift_date_strict
from utils import (
    ENHANCED_FEATURE_COLS,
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

OOD_WEATHER_COLS = ["temp", "hum", "windspeed", "weathersit", "day_rain_hrs", "day_obs_hrs", "obs_around_12h"]


def asymmetric_dispatch_cost(y_true: np.ndarray, dispatch: np.ndarray, c_o: float = 1.0, c_u: float = 3.0) -> float:
    """非对称调度损失：多调一辆成本 c_o，缺一辆损失 c_u（默认 c_u = 3 c_o）。"""
    y_true = np.asarray(y_true, dtype=float)
    dispatch = np.asarray(dispatch, dtype=float)
    return float(np.mean(c_o * np.maximum(dispatch - y_true, 0.0) + c_u * np.maximum(y_true - dispatch, 0.0)))


def extreme_weather_masks(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """三档统一口径的极端天气筛选掩码（训练集、验证集、测试集完全共用同一标准）。"""
    ws = df["weathersit"].to_numpy()
    hum = df["hum"].to_numpy()
    wind = df["windspeed"].to_numpy()
    rain_hrs = df["day_rain_hrs"].to_numpy()
    return {
        "tier_a_weathersit_ge3": ws >= 3,
        "tier_b_rain_or_heavy_day": (ws >= 3) | (rain_hrs >= 6),
        "tier_c_severe_storm": (ws >= 3) & (hum >= 0.85) & (wind >= 0.35),
    }


def compute_weather_ood_scores(tr: pd.DataFrame, target_df: pd.DataFrame) -> np.ndarray:
    """基于气象与观测完整性上下文空间的 15-NN 稀疏度计算极端天气 OOD 异常度。"""
    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(tr[OOD_WEATHER_COLS].to_numpy(dtype=float))
    Z_te = scaler.transform(target_df[OOD_WEATHER_COLS].to_numpy(dtype=float))

    nn = NearestNeighbors(n_neighbors=15, metric="euclidean")
    nn.fit(Z_tr)
    dist_tr, _ = nn.kneighbors(Z_tr)
    dist_te, _ = nn.kneighbors(Z_te)

    ref_q98 = float(np.quantile(dist_tr[:, -1], 0.98))
    ref_med = float(np.median(dist_tr[:, -1]))
    raw_score = (dist_te[:, -1] - ref_med) / (ref_q98 - ref_med + 1e-6)
    gap_boost = np.where(target_df["day_obs_hrs"].to_numpy() < 16, 1.0, 0.0)
    return np.clip(raw_score, 0.0, 4.0) + gap_boost


def compute_day_grouped_oof_residuals(df_tr: pd.DataFrame, drift_date: Optional[str]) -> np.ndarray:
    """
    在训练集上按天分组（防止相邻小时泄露）做 5 折交叉验证，生成样本外 log1p 残差，
    用于训练异方差残差尺度模型 sigma(x) 与不对称残差分位数模型 r_05(x), r_75(x), r_95(x)。
    """
    days = df_tr["dteday"].unique()
    day_to_fold = {d: i % 5 for i, d in enumerate(days)}
    folds = df_tr["dteday"].map(day_to_fold).to_numpy()
    oof_res = np.zeros(len(df_tr), dtype=float)
    X_cat = prep_categorical_df(df_tr)
    y_log = np.log1p(df_tr["cnt"].to_numpy(dtype=float))

    for k in range(5):
        m_tr = folds != k
        m_va = folds == k
        tr_k = df_tr.iloc[m_tr].reset_index(drop=True)
        va_k = df_tr.iloc[m_va].reset_index(drop=True)
        has_post = bool((drift_date is not None) and int((tr_k["dteday"] >= drift_date).sum()) >= 120)
        _, b_tr, b_va, _ = fit_stage1_additive(tr_k, va_k, "cnt", drift_date, use_drift=has_post)
        mdl = deterministic_lgb(
            objective="huber", alpha=0.55, n_estimators=450, learning_rate=0.04, num_leaves=31,
            min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            cat_smooth=20.0, random_state=SEED + k,
        )
        mdl.fit(X_cat.iloc[m_tr], y_log[m_tr] - b_tr)
        oof_res[m_va] = y_log[m_va] - (b_va + mdl.predict(X_cat.iloc[m_va]))
    return oof_res


def fit_residual_uq_models(
    df_train: pd.DataFrame,
    oof_res: np.ndarray,
) -> Tuple[Dict[float, object], object]:
    """基于 OOF 残差拟合不对称残差分位数模型 (q05, q75, q95) 与异方差绝对残差尺度模型 sigma(x)。"""
    X_cat = prep_categorical_df(df_train)
    q_models: Dict[float, object] = {}
    for q in (0.05, 0.75, 0.95):
        m_q = deterministic_lgb(
            objective="quantile", alpha=q, extra_trees=True,
            n_estimators=320, learning_rate=0.04, num_leaves=23, min_child_samples=35,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_lambda=3.0,
            cat_smooth=20.0, random_state=SEED,
        )
        m_q.fit(X_cat, oof_res)
        q_models[q] = m_q

    m_sig = deterministic_lgb(
        objective="regression_l1", extra_trees=True,
        n_estimators=260, learning_rate=0.04, num_leaves=23, min_child_samples=35,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_lambda=3.0,
        cat_smooth=20.0, random_state=SEED,
    )
    m_sig.fit(X_cat, np.abs(oof_res))
    return q_models, m_sig


def calibrate_local_cqr(
    q_models: Dict[float, object],
    m_sig: object,
    cal_df: pd.DataFrame,
    mu_cal: np.ndarray,
    alpha_interval: float = 0.10,
    tau_dispatch: float = 0.75,
) -> Dict[str, float]:
    """在严格时间校准集上计算局部尺度归一化 CQR 边距（90% 区间与 75% 报童调度）。"""
    X_cal = prep_categorical_df(cal_df)
    r_cal = np.log1p(cal_df["cnt"].to_numpy(dtype=float)) - mu_cal
    sig_cal = np.clip(m_sig.predict(X_cal), 0.08, 1.5)
    q05_cal = q_models[0.05].predict(X_cal)
    q95_cal = q_models[0.95].predict(X_cal)
    q75_cal = q_models[0.75].predict(X_cal)
    n_c = len(cal_df)

    nc_90 = np.maximum(q05_cal - r_cal, r_cal - q95_cal) / sig_cal
    q_nc90 = float(np.quantile(nc_90, min((1.0 - alpha_interval) * (1.0 + 1.0 / n_c), 1.0), method="higher"))

    nc_75 = (r_cal - q75_cal) / sig_cal
    q_nc75 = float(np.quantile(nc_75, min(tau_dispatch * (1.0 + 1.0 / n_c), 1.0), method="higher"))
    z_sig75 = float(np.quantile(r_cal / sig_cal, min(tau_dispatch * (1.0 + 1.0 / n_c), 1.0), method="higher"))

    return {"q_nc90": q_nc90, "q_nc75": q_nc75, "z_sig75": z_sig75}


def predict_uq_and_dispatch(
    q_models: Dict[float, object],
    m_sig: object,
    calib: Dict[str, float],
    target_df: pd.DataFrame,
    mu_target: np.ndarray,
    ood_scores: np.ndarray,
) -> Dict[str, np.ndarray]:
    """输出未校准区间、局部尺度 CQR 区间、OOD 非对称扩张区间及报童 Q75 估计调度量。"""
    X_cat = prep_categorical_df(target_df)
    sig = np.clip(m_sig.predict(X_cat), 0.08, 1.5)
    q05 = q_models[0.05].predict(X_cat)
    q95 = q_models[0.95].predict(X_cat)
    q75 = q_models[0.75].predict(X_cat)

    lo_raw = np.expm1(np.clip(mu_target + q05, 0.0, None))
    hi_raw = np.maximum(np.expm1(np.clip(mu_target + q95, 0.0, None)), lo_raw)

    lo_cqr = np.expm1(np.clip(mu_target + q05 - calib["q_nc90"] * sig, 0.0, None))
    hi_cqr = np.maximum(np.expm1(np.clip(mu_target + q95 + calib["q_nc90"] * sig, 0.0, None)), lo_cqr)

    # 非对称 OOD 极端天气不确定性扩张：风暴以需求骤降为主，下界强扩张逼近0、上界温和扩张
    ood_extra = np.maximum(ood_scores - 1.0, 0.0) * 0.25
    lo_ood = np.expm1(np.clip(mu_target + q05 - calib["q_nc90"] * sig - ood_extra * 1.4, 0.0, None))
    hi_ood = np.maximum(np.expm1(np.clip(mu_target + q95 + calib["q_nc90"] * sig + ood_extra * 0.25, 0.0, None)), lo_ood)

    # 报童 Q75 估计器对比：主方案采用更简洁且双验证集成本均最低的单一局部尺度 LocSig75
    disp_sig75_log = mu_target + calib["z_sig75"] * sig
    disp_res75_log = mu_target + q75 + calib["q_nc75"] * sig
    disp_blend_log = 0.6 * disp_sig75_log + 0.4 * disp_res75_log

    return {
        "lo_raw": lo_raw,
        "hi_raw": hi_raw,
        "lo_cqr": lo_cqr,
        "hi_cqr": hi_cqr,
        "lo_ood": lo_ood,
        "hi_ood": hi_ood,
        "disp_locsig75": np.expm1(np.clip(disp_sig75_log, 0.0, None)),
        "disp_res75": np.expm1(np.clip(disp_res75_log, 0.0, None)),
        "disp_blend": np.expm1(np.clip(disp_blend_log, 0.0, None)),
    }


def eval_standalone_quantile_lgb_cqr(
    df_fit: pd.DataFrame,
    df_cal: pd.DataFrame,
    df_val: pd.DataFrame,
) -> Dict:
    """可复现的独立分位数 LightGBM（Split CQR，校准后不重训）基线，供与残差中心化局部尺度 CQR 公平对比。"""
    X_fit = prep_categorical_df(df_fit)
    X_cal = prep_categorical_df(df_cal)
    X_val = prep_categorical_df(df_val)
    y_fit_log = np.log1p(df_fit["cnt"].to_numpy(dtype=float))
    y_cal_log = np.log1p(df_cal["cnt"].to_numpy(dtype=float))
    y_val = df_val["cnt"].to_numpy(dtype=float)

    q_preds_cal, q_preds_val = {}, {}
    for q in (0.05, 0.75, 0.95):
        m = deterministic_lgb(
            objective="quantile", alpha=q, n_estimators=400, learning_rate=0.05,
            num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.8,
            cat_smooth=20.0, random_state=SEED,
        )
        m.fit(X_fit, y_fit_log)
        q_preds_cal[q] = m.predict(X_cal)
        q_preds_val[q] = m.predict(X_val)

    n_c = len(df_cal)
    nc90 = np.maximum(q_preds_cal[0.05] - y_cal_log, y_cal_log - q_preds_cal[0.95])
    q_add90 = float(np.quantile(nc90, min(0.90 * (1.0 + 1.0 / n_c), 1.0), method="higher"))
    lo_cqr = np.expm1(np.clip(q_preds_val[0.05] - q_add90, 0.0, None))
    hi_cqr = np.maximum(np.expm1(np.clip(q_preds_val[0.95] + q_add90, 0.0, None)), lo_cqr)

    nc75 = y_cal_log - q_preds_cal[0.75]
    q_add75 = float(np.quantile(nc75, min(0.75 * (1.0 + 1.0 / n_c), 1.0), method="higher"))
    disp_cqr = np.expm1(np.clip(q_preds_val[0.75] + q_add75, 0.0, None))

    return {
        "cqr_90_coverage": round(float(np.mean((y_val >= lo_cqr) & (y_val <= hi_cqr))), 4),
        "cqr_90_mean_width": round(float(np.mean(hi_cqr - lo_cqr)), 2),
        "q75_cqr_dispatch_cost": round(asymmetric_dispatch_cost(y_val, disp_cqr), 2),
    }


def apply_delivery_monotonicity(
    pt: np.ndarray,
    lo_ood: np.ndarray,
    hi_ood: np.ndarray,
    disp: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    验证集与测试集交付统一采用的单调后处理规则（保证 0 <= lower <= cnt <= dispatch <= upper）：
    返回 (cnt_clean, lower_clean, upper_clean, dispatch_clean, n_upper_raised_by_dispatch)。
    """
    pt_c = np.clip(pt, 0.0, None)
    lo_c = np.clip(np.minimum(lo_ood, pt_c), 0.0, None)
    disp_c = np.maximum(disp, pt_c)
    n_raised = int((hi_ood < disp_c).sum())
    hi_c = np.maximum(hi_ood, disp_c)
    return pt_c, lo_c, hi_c, disp_c, n_raised


def _summarize_uq_eval(
    df_val: pd.DataFrame,
    pt_val: np.ndarray,
    out: Dict[str, np.ndarray],
    seg_cut_date: Optional[str] = None,
) -> Dict:
    """汇总某一组点预测与区间/调度输出在验证集及三档统一极端天气子集上的全部指标（与提交后处理完全一致）。"""
    y_val = df_val["cnt"].to_numpy(dtype=float)
    pt_c, lo_deliv, hi_deliv, disp_deliv, n_upper_raised = apply_delivery_monotonicity(
        pt_val, out["lo_ood"], out["hi_ood"], out["disp_locsig75"]
    )

    c_pt = asymmetric_dispatch_cost(y_val, pt_c)
    c_12 = asymmetric_dispatch_cost(y_val, pt_c * 1.20)
    c_locsig = asymmetric_dispatch_cost(y_val, disp_deliv)
    c_locsig_round = asymmetric_dispatch_cost(y_val, np.round(disp_deliv))
    c_locsig_ceil = asymmetric_dispatch_cost(y_val, np.ceil(disp_deliv))
    c_res = asymmetric_dispatch_cost(y_val, np.maximum(out["disp_res75"], pt_c))
    c_blend = asymmetric_dispatch_cost(y_val, np.maximum(out["disp_blend"], pt_c))

    masks = extreme_weather_masks(df_val)
    extreme_tiers = {}
    for m_name, mask in masks.items():
        n_m = int(mask.sum())
        extreme_tiers[m_name] = {
            "n_hrs": n_m,
            "normal_rmsle": round(rmsle(y_val[~mask], pt_c[~mask]), 4) if (~mask).any() else None,
            "extreme_rmsle": round(rmsle(y_val[mask], pt_c[mask]), 4) if n_m > 0 else None,
            "raw_coverage": round(float(np.mean((y_val[mask] >= out["lo_raw"][mask]) & (y_val[mask] <= out["hi_raw"][mask]))), 4) if n_m > 0 else None,
            "cqr_ood_coverage": round(float(np.mean((y_val[mask] >= lo_deliv[mask]) & (y_val[mask] <= hi_deliv[mask]))), 4) if n_m > 0 else None,
        }

    # 若验证集跨越估计变点（如 2012-07~09），事后分段诊断变点前后与 7 月单月覆盖率及越界方向
    seg_diag = None
    if seg_cut_date is not None:
        d_arr = df_val["dteday"].to_numpy()
        pre_m = d_arr < seg_cut_date
        post_m = d_arr >= seg_cut_date
        jul_m = (d_arr >= "2012-07-01") & (d_arr <= "2012-07-31")
        if pre_m.any() and post_m.any():
            def _seg_stat(m: np.ndarray) -> Dict:
                hit = (y_val[m] >= lo_deliv[m]) & (y_val[m] <= hi_deliv[m])
                above = y_val[m] > hi_deliv[m]
                below = y_val[m] < lo_deliv[m]
                return {
                    "n_hrs": int(m.sum()),
                    "n_hits": int(hit.sum()),
                    "coverage": round(float(hit.mean()), 4),
                    "n_misses": int((~hit).sum()),
                    "n_above_upper": int(above.sum()),
                    "n_below_lower": int(below.sum()),
                }

            seg_diag = {
                "cut_date": seg_cut_date,
                "pre_cut": _seg_stat(pre_m),
                "post_cut": _seg_stat(post_m),
                "july_2012_only": _seg_stat(jul_m) if jul_m.any() else None,
            }

    return {
        "n_val": int(len(df_val)),
        "point_rmsle": round(rmsle(y_val, pt_c), 5),
        "nominal_interval_level": 0.90,
        "n_upper_raised_by_delivery_rule": n_upper_raised,
        "raw_residual_quantile_90": {
            "coverage": round(float(np.mean((y_val >= out["lo_raw"]) & (y_val <= out["hi_raw"]))), 4),
            "mean_width": round(float(np.mean(out["hi_raw"] - out["lo_raw"])), 2),
        },
        "local_cqr_90": {
            "coverage": round(float(np.mean((y_val >= out["lo_cqr"]) & (y_val <= out["hi_cqr"]))), 4),
            "mean_width": round(float(np.mean(out["hi_cqr"] - out["lo_cqr"])), 2),
        },
        "local_cqr_ood_aware_90": {
            "coverage": round(float(np.mean((y_val >= lo_deliv) & (y_val <= hi_deliv))), 4),
            "mean_width": round(float(np.mean(hi_deliv - lo_deliv)), 2),
        },
        "segmented_coverage_diagnostic": seg_diag,
        "extreme_weather_unified_tiers": extreme_tiers,
        "dispatch_cost_cu3_co1": {
            "point_pred_cost": round(c_pt, 2),
            "fixed_1.2x_point_cost": round(c_12, 2),
            "q75_locsig_cost": round(c_locsig, 2),
            "q75_locsig_round_int_cost": round(c_locsig_round, 2),
            "q75_locsig_ceil_int_cost": round(c_locsig_ceil, 2),
            "q75_res_cqr_cost": round(c_res, 2),
            "q75_blend_60_40_cost": round(c_blend, 2),
            "primary_estimator": "q75_locsig",
            "primary_empirical_service_level": round(float(np.mean(y_val <= disp_deliv)), 4),
            "cost_reduction_vs_point_pct": round((1.0 - c_locsig / c_pt) * 100.0, 2),
            "cost_reduction_vs_1.2x_pct": round((1.0 - c_locsig / c_12) * 100.0, 2),
        },
    }


def run_q5() -> Dict:
    ensure_dirs()
    setup_plot_style()

    train_raw, test_raw = load_raw_data()
    train_c, test_c, audit_clean = clean_datasets(train_raw, test_raw)
    tr_all, te_all = build_enhanced_features(train_c, test_c)

    # 严格按各阶段可见历史分别检测变点（杜绝 9 月验证提前使用 9 月标签！）
    drift_date_pre_sep = detect_drift_date_strict(
        tr_all[tr_all["dteday"] <= "2012-08-31"].reset_index(drop=True),
        fit_end="2012-05-31",
        mon_start="2012-06-01",
    )["estimated_drift_date"]
    drift_date_full = detect_drift_date_strict(
        tr_all,
        fit_end="2012-05-31",
        mon_start="2012-06-01",
    )["estimated_drift_date"]

    # =========================================================================
    # Q5.1 & Q5.3: 严格时序验证（同时汇报严格固定模型 Split CQR 与并入校准集重训近似版）
    # =========================================================================
    uq_eval = {}
    val_sep_bundle = {}

    split_specs = [
        ("post_drift_1month_val_2012_09", "2012-07-31", "2012-08-01", "2012-08-31", "2012-09-01", "2012-09-30", drift_date_pre_sep),
        ("future_3month_val_2012_07_09", "2012-05-31", "2012-06-01", "2012-06-30", "2012-07-01", "2012-09-30", None),
    ]

    for tag, fit_end, cal_start, cal_end, val_start, val_end, fold_drift in split_specs:
        df_fit = tr_all[tr_all["dteday"] <= fit_end].reset_index(drop=True)
        df_cal = tr_all[(tr_all["dteday"] >= cal_start) & (tr_all["dteday"] <= cal_end)].reset_index(drop=True)
        df_fitcal = tr_all[tr_all["dteday"] <= cal_end].reset_index(drop=True)
        df_val = tr_all[(tr_all["dteday"] >= val_start) & (tr_all["dteday"] <= val_end)].reset_index(drop=True)

        # (A) 严格固定模型 Split CQR：fit 上训练点模型与残差模型 -> cal 上校准 -> 冻结模型直接预测 val（不重训）
        mu_cal_fixed, _ = predict_super_ensemble_log(df_fit, df_cal, drift_date=fold_drift, enable_drift=False)
        mu_val_fixed, _ = predict_super_ensemble_log(df_fit, df_val, drift_date=fold_drift, enable_drift=False)
        oof_fit = compute_day_grouped_oof_residuals(df_fit, drift_date=None)
        q_m_fit, sig_m_fit = fit_residual_uq_models(df_fit, oof_fit)
        calib_strict = calibrate_local_cqr(q_m_fit, sig_m_fit, df_cal, mu_cal_fixed, alpha_interval=0.10, tau_dispatch=0.75)
        ood_val_fixed = compute_weather_ood_scores(df_fit, df_val)
        out_strict = predict_uq_and_dispatch(q_m_fit, sig_m_fit, calib_strict, df_val, mu_val_fixed, ood_val_fixed)

        # (B) 工程重训近似版：并入 df_cal 重训点模型与残差模型（利用 8 月漂移后数据提升点预测，沿用 calib_strict 作近似校准）
        mu_val_refit, _ = predict_super_ensemble_log(df_fitcal, df_val, drift_date=fold_drift, enable_drift=(fold_drift is not None))
        oof_fc = compute_day_grouped_oof_residuals(df_fitcal, drift_date=fold_drift)
        q_m_fc, sig_m_fc = fit_residual_uq_models(df_fitcal, oof_fc)
        ood_val_fc = compute_weather_ood_scores(df_fitcal, df_val)
        out_refit = predict_uq_and_dispatch(q_m_fc, sig_m_fc, calib_strict, df_val, mu_val_refit, ood_val_fc)

        # (C) 可复现的独立分位数树 Split CQR 基线
        standalone_q_base = eval_standalone_quantile_lgb_cqr(df_fit, df_cal, df_val)

        seg_cut = drift_date_full if tag == "future_3month_val_2012_07_09" else None
        uq_eval[tag] = {
            "split_dates": {"fit_end": fit_end, "cal": f"{cal_start} ~ {cal_end}", "val": f"{val_start} ~ {val_end}"},
            "drift_date_used_in_split": fold_drift,
            "cqr_calibration": {k: round(v, 4) for k, v in calib_strict.items()},
            "strict_fixed_model_split_cqr": _summarize_uq_eval(df_val, np.expm1(mu_val_fixed), out_strict, seg_cut_date=seg_cut),
            "refit_after_calib_approx": _summarize_uq_eval(df_val, np.expm1(mu_val_refit), out_refit, seg_cut_date=seg_cut),
            "standalone_quantile_lgb_cqr_baseline": standalone_q_base,
        }

        if tag == "post_drift_1month_val_2012_09":
            pt_b, lo_b, hi_b, disp_b, _ = apply_delivery_monotonicity(
                np.expm1(mu_val_refit), out_refit["lo_ood"], out_refit["hi_ood"], out_refit["disp_locsig75"]
            )
            val_sep_bundle = {
                "df_val": df_val,
                "pt": pt_b,
                "lo_cqr": lo_b,
                "hi_cqr": hi_b,
                "disp": disp_b,
            }

    # =========================================================================
    # Q5.2: 全量重训练生成提交文件 + 纯树基线测试均值对照 + 统一口径极端天气诊断
    # =========================================================================
    test_mu_log, final_ens_meta = predict_super_ensemble_log(tr_all, te_all, drift_date=drift_date_full, enable_drift=True)
    test_cnt_pred = np.expm1(test_mu_log)

    # 额外记录“纯单树 LightGBM (90维，无 Stage-1 加性外推)”在测试集上的预测均值，供报告严格可复现对比
    pure_tree_mdl = deterministic_lgb(
        n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
    )
    pure_tree_mdl.fit(tr_all[ENHANCED_FEATURE_COLS], np.log1p(tr_all["cnt"]))
    pure_tree_test_pred = np.expm1(np.clip(pure_tree_mdl.predict(te_all[ENHANCED_FEATURE_COLS]), 0.0, None))

    # 用 2012-09（处于漂移后稳态期）标定测试期 CQR 边距（fit_cal_base <= 08-31 仅用 drift_date_pre_sep，无 9 月泄露），
    # 再并入全量训练集重训部署模型（重训后沿用校准系数，属工程近似）
    fit_cal_base = tr_all[tr_all["dteday"] <= "2012-08-31"].reset_index(drop=True)
    cal_final = tr_all[tr_all["dteday"] >= "2012-09-01"].reset_index(drop=True)
    mu_cal_final, _ = predict_super_ensemble_log(fit_cal_base, cal_final, drift_date=drift_date_pre_sep, enable_drift=True)
    oof_cal_base = compute_day_grouped_oof_residuals(fit_cal_base, drift_date=drift_date_pre_sep)
    q_m_base, sig_m_base = fit_residual_uq_models(fit_cal_base, oof_cal_base)
    final_calib = calibrate_local_cqr(q_m_base, sig_m_base, cal_final, mu_cal_final, alpha_interval=0.10, tau_dispatch=0.75)

    oof_full = compute_day_grouped_oof_residuals(tr_all, drift_date=drift_date_full)
    q_m_full, sig_m_full = fit_residual_uq_models(tr_all, oof_full)
    ood_test = compute_weather_ood_scores(tr_all, te_all)
    te_out = predict_uq_and_dispatch(q_m_full, sig_m_full, final_calib, te_all, test_mu_log, ood_test)

    test_cnt_pred, test_lower, test_upper, test_dispatch, n_test_upper_raised = apply_delivery_monotonicity(
        test_cnt_pred, te_out["lo_ood"], te_out["hi_ood"], te_out["disp_locsig75"]
    )

    sub = pd.DataFrame({
        "id": te_all["id"].astype(int),
        "cnt": np.round(test_cnt_pred, 4),
    })
    sub.to_csv(SUBMISSION_PATH, index=False)

    sub_q5 = pd.DataFrame({
        "id": te_all["id"].astype(int),
        "cnt": np.round(test_cnt_pred, 4),
        "lower": np.round(test_lower, 4),
        "upper": np.round(test_upper, 4),
        "dispatch": np.round(test_dispatch, 4),
    })
    sub_q5.to_csv(SUBMISSION_Q5_PATH, index=False)

    # 统一三档极端天气统计（训练 / 两验证集 / 测试集完全一致口径）
    tr_masks = extreme_weather_masks(tr_all)
    te_masks = extreme_weather_masks(te_all)
    v9_masks = extreme_weather_masks(tr_all[tr_all["dteday"] >= "2012-09-01"])
    v79_masks = extreme_weather_masks(tr_all[tr_all["dteday"] >= "2012-07-01"])
    unified_counts = {}
    for k in tr_masks:
        unified_counts[k] = {
            "train_hrs": int(tr_masks[k].sum()),
            "train_pct": round(float(tr_masks[k].mean() * 100.0), 2),
            "val_2012_09_hrs": int(v9_masks[k].sum()),
            "val_2012_07_09_hrs": int(v79_masks[k].sum()),
            "test_hrs": int(te_masks[k].sum()),
            "test_pct": round(float(te_masks[k].mean() * 100.0), 2),
        }

    te_diag = te_all[["id", "dteday", "hr", "weathersit", "temp", "hum", "windspeed", "day_obs_hrs"]].copy()
    te_diag["cnt_pred"] = test_cnt_pred
    te_diag["lower"] = test_lower
    te_diag["upper"] = test_upper
    te_diag["width"] = test_upper - test_lower
    te_diag["rel_width"] = te_diag["width"] / (te_diag["cnt_pred"] + 1.0)
    te_diag["dispatch"] = test_dispatch
    te_diag["ood_score"] = ood_test

    sandy_mask = te_diag["dteday"].isin(["2012-10-28", "2012-10-29", "2012-10-30"])
    blizzard_mask = te_diag["dteday"] == "2012-12-26"
    normal_mask = ~(sandy_mask | blizzard_mask)

    extreme_test_report = {
        "test_ground_truth_available": False,
        "note": "测试集不含真实 cnt 标签，因此测试期极端天气的真实误差与覆盖率不可直接观测；下文结合统一口径验证压力测试与测试期 OOD 响应进行间接诊断。",
        "unified_extreme_weather_counts": unified_counts,
        "train_severe_storm_raw_dedup": audit_clean["train_severe_storm_raw_dedup"],
        "train_severe_storm_post_clean": audit_clean["train_severe_storm_post_clean"],
        "train_weathersit4_count": int((tr_all["weathersit"] == 4).sum()),
        "test_weathersit4_count": int((te_all["weathersit"] == 4).sum()),
        "train_days_lt18h_count": int((tr_all.groupby("dteday")["hr"].count() < 18).sum()),
        "test_days_lt18h_count": int((te_all.groupby("dteday")["hr"].count() < 18).sum()),
        "all_test_ood_gt1_trigger_hrs": int((te_diag["ood_score"] > 1.0).sum()),
        "hurricane_sandy_2012_10_28_30": {
            "n_hrs_in_test": int(sandy_mask.sum()),
            "ood_gt1_trigger_hrs": int((te_diag.loc[sandy_mask, "ood_score"] > 1.0).sum()),
            "missing_hrs_2012_10_29": int(24 - (te_diag["dteday"] == "2012-10-29").sum()),
            "missing_hrs_2012_10_30": int(24 - (te_diag["dteday"] == "2012-10-30").sum()),
            "mean_ood_score": round(float(te_diag.loc[sandy_mask, "ood_score"].mean()), 3),
            "mean_rel_interval_width": round(float(te_diag.loc[sandy_mask, "rel_width"].mean()), 3),
            "mean_cnt_pred": round(float(te_diag.loc[sandy_mask, "cnt_pred"].mean()), 2),
        },
        "winter_storm_2012_12_26": {
            "n_hrs_in_test": int(blizzard_mask.sum()),
            "ood_gt1_trigger_hrs": int((te_diag.loc[blizzard_mask, "ood_score"] > 1.0).sum()),
            "rain_snow_hrs": int((te_diag.loc[blizzard_mask, "weathersit"] >= 3).sum()),
            "mean_ood_score": round(float(te_diag.loc[blizzard_mask, "ood_score"].mean()), 3),
            "mean_rel_interval_width": round(float(te_diag.loc[blizzard_mask, "rel_width"].mean()), 3),
            "mean_cnt_pred": round(float(te_diag.loc[blizzard_mask, "cnt_pred"].mean()), 2),
        },
        "normal_test_days": {
            "ood_gt1_trigger_hrs": int((te_diag.loc[normal_mask, "ood_score"] > 1.0).sum()),
            "mean_ood_score": round(float(te_diag.loc[normal_mask, "ood_score"].mean()), 3),
            "mean_rel_interval_width": round(float(te_diag.loc[normal_mask, "rel_width"].mean()), 3),
            "mean_cnt_pred": round(float(te_diag.loc[normal_mask, "cnt_pred"].mean()), 2),
        },
    }

    # ---------- 绘图 Q5 ----------
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.5))
    vdf = val_sep_bundle["df_val"]
    v_mask = (vdf["dteday"] >= "2012-09-15") & (vdf["dteday"] <= "2012-09-20")
    x_v = np.arange(int(v_mask.sum()))
    ax = axes[0]
    ax.fill_between(x_v, val_sep_bundle["lo_cqr"][v_mask], val_sep_bundle["hi_cqr"][v_mask],
                    color="#1f77b4", alpha=0.22, label="90% 局部尺度残差 CQR+OOD 区间")
    ax.plot(x_v, vdf.loc[v_mask, "cnt"].to_numpy(), color="black", lw=1.4, label="真实租车量 cnt")
    ax.plot(x_v, val_sep_bundle["pt"][v_mask], color="#1f77b4", lw=1.6, ls="--", label="超集集成点预测 cnt")
    ax.plot(x_v, val_sep_bundle["disp"][v_mask], color="#d62728", lw=1.5, ls="-.", label="异方差共形 Q75 调度估计 (LocSig75)")
    ax.set_title("(a) 2012-09-15~20 验证集逐小时预测区间与报童 Q75 调度估计（含 9-18 暴雨日）")
    ax.set_xlabel("连续小时序号")
    ax.set_ylabel("租车量 / 调度量")
    ax.legend(ncol=2, fontsize=9)

    t_mask = (te_diag["dteday"] >= "2012-10-25") & (te_diag["dteday"] <= "2012-11-02")
    t_sub = te_diag.loc[t_mask].reset_index(drop=True)
    x_t = np.arange(len(t_sub))
    ax = axes[1]
    ax.fill_between(x_t, t_sub["lower"], t_sub["upper"], color="#ff7f0e", alpha=0.25, label="90% 局部尺度残差 CQR+OOD 区间")
    ax.plot(x_t, t_sub["cnt_pred"], color="#1f77b4", lw=1.7, label="测试集超集集成点预测 cnt")
    ax.plot(x_t, t_sub["dispatch"], color="#d62728", lw=1.5, ls="--", label="异方差共形 Q75 调度估计 (LocSig75)")
    sandy_idx = t_sub.index[t_sub["dteday"].isin(["2012-10-28", "2012-10-29", "2012-10-30"])]
    if len(sandy_idx) > 0:
        ax.axvspan(sandy_idx.min(), sandy_idx.max(), color="#d62728", alpha=0.10, label="飓风桑迪极端天气区（10-29 仅存 1h 记录）")
    ax.set_title("(b) 测试集 2012-10-25~11-02 桑迪飓风期预测区间与非对称 OOD 不确定性扩张（无真值标签）")
    ax.set_xlabel("测试集连续记录序号")
    ax.set_ylabel("预测租车量 / 调度量")
    ax.legend(ncol=2, fontsize=9)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "q5_uncertainty_dispatch_and_sandy.png")
    plt.close()

    q5_summary = {
        "drift_dates_used": {
            "val_2012_09_pre_sep_strict": drift_date_pre_sep,
            "final_test_full_train": drift_date_full,
        },
        "validation_uq_and_dispatch": uq_eval,
        "final_test_model_calibration": {
            "calibration_note": "采用 2012-09 漂移后稳态期标定边距并全量重训部署（属工程近似方案）",
            "super_ensemble_meta": final_ens_meta,
            "local_cqr_calib_on_sep2012": {k: round(v, 4) for k, v in final_calib.items()},
        },
        "extreme_weather_analysis": extreme_test_report,
        "submission_verification": {
            "submission_rows": int(len(sub)),
            "submission_q5_rows": int(len(sub_q5)),
            "n_test_upper_raised_by_delivery_rule": n_test_upper_raised,
            "cnt_mean": round(float(sub["cnt"].mean()), 2),
            "pure_tree_lgb_90fe_test_cnt_mean": round(float(pure_tree_test_pred.mean()), 2),
            "cnt_min": round(float(sub["cnt"].min()), 4),
            "cnt_max": round(float(sub["cnt"].max()), 2),
            "dispatch_mean": round(float(sub_q5["dispatch"].mean()), 2),
            "interval_mean_width": round(float((sub_q5["upper"] - sub_q5["lower"]).mean()), 2),
            "monotonic_ok": bool(
                (sub_q5["lower"] <= sub_q5["cnt"]).all()
                and (sub_q5["cnt"] <= sub_q5["dispatch"]).all()
                and (sub_q5["dispatch"] <= sub_q5["upper"]).all()
            ),
            "any_nan": bool(sub.isna().any().any() or sub_q5.isna().any().any()),
        },
    }
    update_summary("Q5_uncertainty_and_dispatch", q5_summary)

    print("\n=== [Q5] 严格固定模型 Split CQR 与重训近似对照、极端天气与报童 Q75 调度 ===")
    for tag, res in uq_eval.items():
        st = res["strict_fixed_model_split_cqr"]
        rf = res["refit_after_calib_approx"]
        sq = res["standalone_quantile_lgb_cqr_baseline"]
        print(f"  [{tag}] (drift={res['drift_date_used_in_split']})")
        print(f"    严格固定模型 Split CQR: RMSLE={st['point_rmsle']:.5f} | 90%覆盖={st['local_cqr_ood_aware_90']['coverage']:.4f} (均宽={st['local_cqr_ood_aware_90']['mean_width']:.2f}) | LocSig75成本={st['dispatch_cost_cu3_co1']['q75_locsig_cost']:.2f} (点={st['dispatch_cost_cu3_co1']['point_pred_cost']:.2f}, 1.2x={st['dispatch_cost_cu3_co1']['fixed_1.2x_point_cost']:.2f})")
        print(f"    并入校准重训近似版    : RMSLE={rf['point_rmsle']:.5f} | 90%覆盖={rf['local_cqr_ood_aware_90']['coverage']:.4f} (均宽={rf['local_cqr_ood_aware_90']['mean_width']:.2f}) | LocSig75成本={rf['dispatch_cost_cu3_co1']['q75_locsig_cost']:.2f} (点={rf['dispatch_cost_cu3_co1']['point_pred_cost']:.2f}, 1.2x={rf['dispatch_cost_cu3_co1']['fixed_1.2x_point_cost']:.2f})")
        print(f"    独立分位数树 CQR 基线 : 90%覆盖={sq['cqr_90_coverage']:.4f} (均宽={sq['cqr_90_mean_width']:.2f}) | Q75成本={sq['q75_cqr_dispatch_cost']:.2f}")
    print(f"  提交核验: 超集集成均值={q5_summary['submission_verification']['cnt_mean']:.2f} vs 纯单树LGBM均值={q5_summary['submission_verification']['pure_tree_lgb_90fe_test_cnt_mean']:.2f} | 均宽={q5_summary['submission_verification']['interval_mean_width']:.2f} | 调度均值={q5_summary['submission_verification']['dispatch_mean']:.2f}")
    return q5_summary


if __name__ == "__main__":
    run_q5()
