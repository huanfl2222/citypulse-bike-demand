"""Q3: 验证方案对比（随机K折 vs 未来3个月前滚时序验证）、目标泄露实证、特征可获取性分层消融与多模型族对比。"""
from typing import Dict, List

import config  # noqa: F401 - 优先设置单线程环境变量
from config import FIG_DIR, N_JOBS, RAW_BASE_FEATURES, SEED, TEMPORAL_FOLDS, ensure_dirs

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

from q2_linear_numpy import (
    NumpyLinearRegressor,
    build_onehot_features,
    build_onehot_with_interactions,
    standardize_fit_transform,
)
from utils import (
    CALENDAR_SOLAR_ONLY_COLS,
    CAUSAL_WEATHER_CALENDAR_COLS,
    ENHANCED_FEATURE_COLS,
    ENHANCED_NO_MISSINGNESS_COLS,
    TREE_FEATURE_COLS,
    build_enhanced_features,
    clean_datasets,
    deterministic_lgb,
    fit_stage1_additive,
    load_raw_data,
    rmsle,
    setup_plot_style,
    update_summary,
)


def evaluate_temporal_cv(df: pd.DataFrame, fit_predict_fn) -> Dict:
    """在 3 个严格面向未来 3 个月的时间前滚折上评估模型。"""
    fold_scores = []
    for fold in TEMPORAL_FOLDS:
        tr = df[df["dteday"] <= fold["train_end"]].reset_index(drop=True)
        va = df[(df["dteday"] >= fold["val_start"]) & (df["dteday"] <= fold["val_end"])].reset_index(drop=True)
        pred_cnt = fit_predict_fn(tr, va)
        score = rmsle(va["cnt"].to_numpy(), pred_cnt)
        fold_scores.append({"fold": fold["name"], "rmsle": round(score, 5), "n_val": int(len(va))})
    mean_score = float(np.mean([f["rmsle"] for f in fold_scores]))
    return {"mean_rmsle": round(mean_score, 5), "folds": fold_scores}


def run_q3() -> Dict:
    ensure_dirs()
    setup_plot_style()

    train_raw, test_raw = load_raw_data()
    train_c, test_c, _ = clean_datasets(train_raw, test_raw)
    train_fe, _ = build_enhanced_features(train_c, test_c)

    y_log_all = np.log1p(train_fe["cnt"].to_numpy(dtype=float))
    y_cnt_all = train_fe["cnt"].to_numpy(dtype=float)

    # ---------- 1. 随机 5 折 CV vs 时序 3 个月前滚 CV（同一 GBDT 模型） ----------
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    hgbr_params = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=SEED)
    lgb_params = dict(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        random_state=SEED,
    )

    def run_random_kfold(feature_cols: List[str], model_type: str = "lgb") -> float:
        oof = np.zeros(len(train_fe))
        X_all = train_fe[feature_cols]
        for tr_idx, va_idx in kf.split(X_all):
            if model_type == "lgb":
                mdl = deterministic_lgb(**lgb_params)
            else:
                mdl = HistGradientBoostingRegressor(**hgbr_params)
            mdl.fit(X_all.iloc[tr_idx], y_log_all[tr_idx])
            oof[va_idx] = np.expm1(np.clip(mdl.predict(X_all.iloc[va_idx]), 0.0, None))
        return rmsle(y_cnt_all, oof)

    rkf_hgbr_base = run_random_kfold(RAW_BASE_FEATURES, "hgbr")
    rkf_lgb_base = run_random_kfold(RAW_BASE_FEATURES, "lgb")
    rkf_lgb_fe = run_random_kfold(TREE_FEATURE_COLS, "lgb")
    rkf_lgb_enh = run_random_kfold(ENHANCED_FEATURE_COLS, "lgb")

    # (b) 泄露对照实验：故意加入 station_load（并在模拟测试集 station_load=-1 上检验崩溃！）
    leak_cols = RAW_BASE_FEATURES + ["station_load"]
    rkf_lgb_leak = run_random_kfold(leak_cols, "lgb")

    def fp_lgb_leak_val(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        mdl = deterministic_lgb(**lgb_params)
        mdl.fit(tr[leak_cols], np.log1p(tr["cnt"]))
        return np.expm1(np.clip(mdl.predict(va[leak_cols]), 0.0, None))

    def fp_lgb_leak_test_sim(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        mdl = deterministic_lgb(**lgb_params)
        mdl.fit(tr[leak_cols], np.log1p(tr["cnt"]))
        va_sim = va[leak_cols].copy()
        va_sim["station_load"] = -1.0
        return np.expm1(np.clip(mdl.predict(va_sim), 0.0, None))

    temp_leak_in_val = evaluate_temporal_cv(train_fe, fp_lgb_leak_val)
    temp_leak_sim_test = evaluate_temporal_cv(train_fe, fp_lgb_leak_test_sim)

    # ---------- 2. 在时序 3 个月验证方案下对比 4 大模型族 + 增强混合架构 ----------
    def fp_ridge_oh(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        Xtr, Xva, _, _ = standardize_fit_transform(build_onehot_features(tr), build_onehot_features(va))
        mdl = NumpyLinearRegressor(l2_alpha=10.0).fit_closed_form(Xtr, np.log1p(tr["cnt"].to_numpy()))
        return np.expm1(np.clip(mdl.predict(Xva), 0.0, None))

    def fp_ridge_interact(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        Xtr, Xva, _, _ = standardize_fit_transform(
            build_onehot_with_interactions(tr), build_onehot_with_interactions(va)
        )
        mdl = NumpyLinearRegressor(l2_alpha=10.0).fit_closed_form(Xtr, np.log1p(tr["cnt"].to_numpy()))
        return np.expm1(np.clip(mdl.predict(Xva), 0.0, None))

    dt_depth_results = []
    depths = [3, 5, 8, 10, 12, 16, 20, None]
    best_dt_depth = None
    best_dt_res = None
    for d in depths:
        train_scores = []

        def fp_dt(tr: pd.DataFrame, va: pd.DataFrame, depth=d) -> np.ndarray:
            mdl = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=5, random_state=SEED)
            mdl.fit(tr[TREE_FEATURE_COLS], np.log1p(tr["cnt"]))
            tr_pred = np.expm1(np.clip(mdl.predict(tr[TREE_FEATURE_COLS]), 0.0, None))
            train_scores.append(rmsle(tr["cnt"].to_numpy(), tr_pred))
            return np.expm1(np.clip(mdl.predict(va[TREE_FEATURE_COLS]), 0.0, None))

        res = evaluate_temporal_cv(train_fe, fp_dt)
        entry = {
            "max_depth": "None" if d is None else d,
            "train_rmsle": round(float(np.mean(train_scores)), 5),
            "val_rmsle": res["mean_rmsle"],
        }
        dt_depth_results.append(entry)
        if best_dt_res is None or res["mean_rmsle"] < best_dt_res["mean_rmsle"]:
            best_dt_res = res
            best_dt_depth = d

    def fp_rf(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        mdl = RandomForestRegressor(
            n_estimators=150, max_depth=18, min_samples_leaf=4,
            max_features=0.7, n_jobs=N_JOBS, random_state=SEED,
        )
        mdl.fit(tr[TREE_FEATURE_COLS], np.log1p(tr["cnt"]))
        return np.expm1(np.clip(mdl.predict(va[TREE_FEATURE_COLS]), 0.0, None))

    def fp_hgbr_base(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        mdl = HistGradientBoostingRegressor(**hgbr_params)
        mdl.fit(tr[RAW_BASE_FEATURES], np.log1p(tr["cnt"]))
        return np.expm1(np.clip(mdl.predict(va[RAW_BASE_FEATURES]), 0.0, None))

    def _make_lgb_fp(cols: List[str]):
        def _fp(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
            mdl = deterministic_lgb(**lgb_params)
            mdl.fit(tr[cols], np.log1p(tr["cnt"]))
            return np.expm1(np.clip(mdl.predict(va[cols]), 0.0, None))
        return _fp

    def _make_hybrid_et_fp(cols: List[str]):
        def _fp(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
            y_tr, b_tr, b_va, _ = fit_stage1_additive(tr, va, "cnt", use_drift=False)
            mdl = deterministic_lgb(
                extra_trees=True, n_estimators=750, learning_rate=0.03, num_leaves=45,
                min_child_samples=18, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=0.2, reg_lambda=2.0, random_state=SEED,
            )
            mdl.fit(tr[cols], y_tr - b_tr)
            return np.expm1(np.clip(b_va + mdl.predict(va[cols]), 0.0, None))
        return _fp

    model_results = {
        "Linear_Ridge_OneHot_alpha10": evaluate_temporal_cv(train_fe, fp_ridge_oh),
        "Linear_Ridge_Interact_alpha10": evaluate_temporal_cv(train_fe, fp_ridge_interact),
        f"DecisionTree_best(depth={best_dt_depth})": best_dt_res,
        "RandomForest": evaluate_temporal_cv(train_fe, fp_rf),
        "HGBR_base_features": evaluate_temporal_cv(train_fe, fp_hgbr_base),
        "LightGBM_base_features": evaluate_temporal_cv(train_fe, _make_lgb_fp(RAW_BASE_FEATURES)),
        "LightGBM_basic_fe_38fe": evaluate_temporal_cv(train_fe, _make_lgb_fp(TREE_FEATURE_COLS)),
        "LightGBM_enhanced_90fe": evaluate_temporal_cv(train_fe, _make_lgb_fp(ENHANCED_FEATURE_COLS)),
        "Hybrid_Additive+LGBM_ET_90fe": evaluate_temporal_cv(train_fe, _make_hybrid_et_fp(ENHANCED_FEATURE_COLS)),
    }

    # ---------- 3. Q3.3 特征可获取性分层对照实验（课程离线测试表 vs 去除前瞻/缺测特征） ----------
    fold_eval_frames = [
        train_fe[(train_fe["dteday"] >= f["val_start"]) & (train_fe["dteday"] <= f["val_end"])]
        for f in TEMPORAL_FOLDS
    ]
    temporal_cv_overlap_info = {
        "total_row_evaluations": int(sum(len(x) for x in fold_eval_frames)),
        "unique_hours_evaluated": int(len(pd.concat(fold_eval_frames).drop_duplicates(subset=["dteday", "hr"]))),
        "note": "三折扩展窗口中 2012-05 与 2012-07 分别在相邻折中被重复评估，折均值非独立样本平均",
    }

    availability_ablation = {
        "feature_counts": {
            "tier1_course_full": len(ENHANCED_FEATURE_COLS),
            "tier2_no_obs_missingness": len(ENHANCED_NO_MISSINGNESS_COLS),
            "tier3_no_explicit_lead_or_dayagg_weather": len(CAUSAL_WEATHER_CALENDAR_COLS),
            "tier4_calendar_solar_only": len(CALENDAR_SOLAR_ONLY_COLS),
        },
        "LightGBM": {
            "tier1_course_full_90fe": model_results["LightGBM_enhanced_90fe"],
            "tier2_no_obs_missingness_87fe": evaluate_temporal_cv(train_fe, _make_lgb_fp(ENHANCED_NO_MISSINGNESS_COLS)),
            "tier3_no_explicit_lead_or_dayagg_73fe": evaluate_temporal_cv(train_fe, _make_lgb_fp(CAUSAL_WEATHER_CALENDAR_COLS)),
            "tier4_calendar_solar_only_37fe": evaluate_temporal_cv(train_fe, _make_lgb_fp(CALENDAR_SOLAR_ONLY_COLS)),
        },
        "Hybrid_Additive_LGBM_ET": {
            "tier1_course_full_90fe": model_results["Hybrid_Additive+LGBM_ET_90fe"],
            "tier2_no_obs_missingness_87fe": evaluate_temporal_cv(train_fe, _make_hybrid_et_fp(ENHANCED_NO_MISSINGNESS_COLS)),
            "tier3_no_explicit_lead_or_dayagg_73fe": evaluate_temporal_cv(train_fe, _make_hybrid_et_fp(CAUSAL_WEATHER_CALENDAR_COLS)),
        },
    }

    # ---------- 绘图: 决策树深度与偏差-方差权衡 + 模型族与验证方案对比 ----------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    x_labels = [str(r["max_depth"]) for r in dt_depth_results]
    x_pos = np.arange(len(x_labels))
    axes[0].plot(x_pos, [r["train_rmsle"] for r in dt_depth_results], marker="o", lw=2.0, label="训练集 RMSLE")
    axes[0].plot(x_pos, [r["val_rmsle"] for r in dt_depth_results], marker="s", lw=2.0, color="#d62728", label="时序验证集 RMSLE")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x_labels)
    axes[0].set_xlabel("决策树最大深度 (max_depth)")
    axes[0].set_ylabel("RMSLE")
    axes[0].set_title("(a) 单棵决策树剪枝深度对偏差-方差的影响")
    axes[0].legend()

    compare_names = [
        "Ridge\n(OneHot)",
        "Ridge\n(+交互)",
        f"决策树\n(d={best_dt_depth})",
        "随机森林\n(RF)",
        "HGBR\n(基础)",
        "LightGBM\n(基础)",
        "LGBM\n(90维增强)",
        "加性+LGBM\n(90维调优)",
        "LGBM随机5折\n(乐观偏差!)",
    ]
    compare_vals = [
        model_results["Linear_Ridge_OneHot_alpha10"]["mean_rmsle"],
        model_results["Linear_Ridge_Interact_alpha10"]["mean_rmsle"],
        best_dt_res["mean_rmsle"],
        model_results["RandomForest"]["mean_rmsle"],
        model_results["HGBR_base_features"]["mean_rmsle"],
        model_results["LightGBM_base_features"]["mean_rmsle"],
        model_results["LightGBM_enhanced_90fe"]["mean_rmsle"],
        model_results["Hybrid_Additive+LGBM_ET_90fe"]["mean_rmsle"],
        rkf_lgb_enh,
    ]
    colors = ["#7f7f7f", "#7f7f7f", "#ff7f0e", "#2ca02c", "#1f77b4", "#1f77b4", "#0b5394", "#1b7837", "#d62728"]
    bars = axes[1].bar(range(len(compare_names)), compare_vals, color=colors, width=0.64)
    for bar, v in zip(bars, compare_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2)
    axes[1].set_xticks(range(len(compare_names)))
    axes[1].set_xticklabels(compare_names, fontsize=7.8)
    axes[1].set_ylabel("RMSLE（越低越好）")
    axes[1].set_title("(b) 时序 3 个月验证下模型族对比与随机 K 折乐观偏差")
    axes[1].set_ylim(0, max(compare_vals) * 1.18)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "q3_validation_and_models.png")
    plt.close()

    q3_summary = {
        "n_enhanced_features": len(ENHANCED_FEATURE_COLS),
        "random_5fold_cv": {
            "HGBR_base_rmsle": round(rkf_hgbr_base, 5),
            "LightGBM_base_rmsle": round(rkf_lgb_base, 5),
            "LightGBM_basic_fe_38fe_rmsle": round(rkf_lgb_fe, 5),
            "LightGBM_enhanced_90fe_rmsle": round(rkf_lgb_enh, 5),
            "LightGBM_with_station_load_LEAK_rmsle": round(rkf_lgb_leak, 5),
        },
        "station_load_leakage_experiment": {
            "temporal_cv_with_station_load_in_val": temp_leak_in_val["mean_rmsle"],
            "temporal_cv_simulating_test_minus1": temp_leak_sim_test["mean_rmsle"],
        },
        "temporal_3month_cv_models": model_results,
        "temporal_cv_overlap_info": temporal_cv_overlap_info,
        "feature_availability_ablation": availability_ablation,
        "decision_tree_depth_curve": dt_depth_results,
        "optimism_gap_lgb_enh": round(
            model_results["LightGBM_enhanced_90fe"]["mean_rmsle"] - rkf_lgb_enh, 5
        ),
    }
    update_summary("Q3_validation_and_trees", q3_summary)

    print("\n=== [Q3] 验证方案与模型族对比 ===")
    print(f"  随机5折 LightGBM(90维增强) RMSLE = {rkf_lgb_enh:.4f} vs 时序3个月前滚 RMSLE = {model_results['LightGBM_enhanced_90fe']['mean_rmsle']:.4f} (乐观偏差 {q3_summary['optimism_gap_lgb_enh']:+.4f})")
    print(f"  station_load 泄露陷阱: 验证集带泄露={temp_leak_in_val['mean_rmsle']:.4f} -> 模拟测试集(-1.0)崩溃至 {temp_leak_sim_test['mean_rmsle']:.4f}!")
    for name, res in model_results.items():
        fold_str = ", ".join(f"{f['fold']}={f['rmsle']:.4f}" for f in res["folds"])
        print(f"  {name:32s}: mean={res['mean_rmsle']:.4f} ({fold_str})")
    print("  [Q3.3 特征可获取性分层消融 (3折时序均值)]")
    for k, v in availability_ablation["LightGBM"].items():
        print(f"    LGBM {k:34s}: {v['mean_rmsle']:.5f}")
    for k, v in availability_ablation["Hybrid_Additive_LGBM_ET"].items():
        print(f"    Hybrid {k:32s}: {v['mean_rmsle']:.5f}")
    return q3_summary


if __name__ == "__main__":
    run_q3()
