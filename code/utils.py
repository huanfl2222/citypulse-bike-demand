"""公共工具函数：评价指标、数据清洗、基础与增强无泄露特征工程、加性趋势-残差超集集成与汇总读写。"""
import json
import os
import sys
from typing import Dict, List, Tuple

import config  # noqa: F401 - 必须在导入 numpy/sklearn/lightgbm 前锁定单线程环境变量
from config import COMMUTE_PEAK_HOURS, N_JOBS, SEED, SUMMARY_PATH, TEST_PATH, TRAIN_PATH, ensure_dirs

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor


def deterministic_lgb(**kw) -> lgb.LGBMRegressor:
    """构造单线程、确定性（deterministic=True, force_row_wise=True）的 LightGBM 回归器。"""
    params = dict(
        n_jobs=N_JOBS,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    params.update(kw)
    return lgb.LGBMRegressor(**params)


def record_environment() -> Dict:
    """记录运行环境版本与线程锁定配置，便于复现核查。"""
    env_info = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "seed": SEED,
        "n_jobs": N_JOBS,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT"),
        "lgb_deterministic": True,
        "lgb_force_row_wise": True,
    }
    update_summary("environment", env_info)
    return env_info


def setup_plot_style() -> None:
    """配置支持中文显示的 Matplotlib 统一样式。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算 RMSLE（对负预测自动截断到 0）。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def rmsle_from_log(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    """直接在 log1p 空间计算 RMSLE（先将 log 预测下界截断至 0）。"""
    y_true_log = np.asarray(y_true_log, dtype=float)
    y_pred_log = np.clip(np.asarray(y_pred_log, dtype=float), 0.0, None)
    return float(np.sqrt(np.mean((y_pred_log - y_true_log) ** 2)))


def load_raw_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    return train, test


def clean_datasets(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    atemp_fit_end: str = "2012-02-29",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    根据 Q1 审计发现执行确定性、无未来验证窗口泄露的数据清洗：
    1. 训练集去重（exact duplicates）并按 (dteday, hr) 升序排列；
    2. 修正 temp > 1 的未归一化摄氏温度异常（原始 145 行 / 去重 144 小时，除以 41）；
    3. 修正 2011-03-10 hum == 0 传感器归零故障（22 小时中 20 条 weathersit=3、2 条为 2，邻时线性插值）；
    4. 修正 2012-08-17 atemp 冻结于 0.2424 的显著异常（仅用 <= atemp_fit_end 的早期正常训练期拟合
       atemp ~ temp 线性关系，杜绝任何验证窗口信息进入清洗参数）；同时扫描连续恒值 atemp 日并记录测试集
       2012-12-29（偏离 <= 0.058，证据不足以确认故障，保守保留）；
    5. 保留 windspeed == 0 原始编码并额外标记 windspeed_is_zero；
    6. 记录 station_load 目标泄露诊断信息（模型训练严格剔除该列）。
    """
    audit_info: Dict = {}
    audit_info["raw_train_rows"] = int(len(train_raw))
    audit_info["raw_test_rows"] = int(len(test_raw))
    audit_info["raw_temp_unit_anomaly_rows"] = int((train_raw["temp"] > 1.0).sum())

    n_exact_dup = int(train_raw.duplicated().sum())
    n_key_dup = int(train_raw.duplicated(subset=["dteday", "hr"]).sum())
    is_train_sorted = bool(
        train_raw[["dteday", "hr"]].equals(train_raw[["dteday", "hr"]].sort_values(["dteday", "hr"]))
    )
    train = train_raw.drop_duplicates().copy()
    train["dt"] = pd.to_datetime(train["dteday"])
    train = train.sort_values(["dt", "hr"]).reset_index(drop=True)

    test = test_raw.copy()
    test["dt"] = pd.to_datetime(test["dteday"])
    test = test.sort_values("id").reset_index(drop=True)

    audit_info["train_exact_duplicates"] = n_exact_dup
    audit_info["train_key_duplicates"] = n_key_dup
    audit_info["train_initially_sorted"] = is_train_sorted
    audit_info["clean_train_rows"] = int(len(train))

    # 清洗前（去重后）强风暴样本数留档，区分插值前后差异
    audit_info["train_severe_storm_raw_dedup"] = int(
        ((train["weathersit"] >= 3) & (train["hum"] >= 0.85) & (train["windspeed"] >= 0.35)).sum()
    )

    temp_anom_mask = train["temp"] > 1.0
    audit_info["temp_unit_anomaly_rows"] = int(temp_anom_mask.sum())
    audit_info["temp_unit_anomaly_dates"] = sorted(train.loc[temp_anom_mask, "dteday"].unique().tolist())
    train.loc[temp_anom_mask, "temp"] = train.loc[temp_anom_mask, "temp"] / 41.0
    test.loc[test["temp"] > 1.0, "temp"] = test.loc[test["temp"] > 1.0, "temp"] / 41.0

    hum_zero_mask = train["hum"] == 0.0
    audit_info["hum_zero_rows"] = int(hum_zero_mask.sum())
    audit_info["hum_zero_dates"] = sorted(train.loc[hum_zero_mask, "dteday"].unique().tolist())
    audit_info["hum_zero_weathersit_counts"] = {
        str(int(k)): int(v) for k, v in train.loc[hum_zero_mask, "weathersit"].value_counts().sort_index().items()
    }
    audit_info["hum_zero_ws2_hours"] = sorted(
        int(h) for h in train.loc[hum_zero_mask & (train["weathersit"] == 2), "hr"].tolist()
    )
    hum_series = train["hum"].replace(0.0, np.nan)
    train["hum"] = hum_series.interpolate(method="linear").bfill().ffill()
    if (test["hum"] == 0.0).any():
        test["hum"] = test["hum"].replace(0.0, np.nan).interpolate(method="linear").bfill().ffill()

    # 扫描连续恒值 atemp 日（单日 >=12h 且 atemp 仅 1 种取值而 temp 有多种取值），涵盖训练集与测试集
    def _scan_constant_atemp(d: pd.DataFrame) -> List[Dict]:
        found = []
        for day, grp in d.groupby("dteday"):
            if len(grp) >= 12 and grp["atemp"].nunique() == 1 and grp["temp"].nunique() > 1:
                rec = {
                    "dteday": str(day),
                    "n_hrs": int(len(grp)),
                    "atemp_const": round(float(grp["atemp"].iloc[0]), 4),
                    "temp_n_unique": int(grp["temp"].nunique()),
                    "temp_min": round(float(grp["temp"].min()), 4),
                    "temp_max": round(float(grp["temp"].max()), 4),
                    "windspeed_n_unique": int(grp["windspeed"].nunique()),
                    "max_abs_temp_minus_atemp": round(float((grp["temp"] - grp["atemp"]).abs().max()), 4),
                }
                if "id" in grp.columns:
                    rec["id_range"] = [int(grp["id"].min()), int(grp["id"].max())]
                found.append(rec)
        return found

    audit_info["train_constant_atemp_suspect_days"] = _scan_constant_atemp(train)
    audit_info["test_constant_atemp_suspect_days"] = _scan_constant_atemp(test)

    atemp_anom_train = (train["temp"] - train["atemp"]).abs() > 0.25
    audit_info["atemp_freeze_rows"] = int(atemp_anom_train.sum())
    audit_info["atemp_freeze_dates"] = sorted(train.loc[atemp_anom_train, "dteday"].unique().tolist())
    # 仅使用早于所有验证窗口（<= atemp_fit_end）的正常训练样本拟合 atemp ~ temp 线性修复参数
    fit_mask = (~atemp_anom_train) & (train["dteday"] <= atemp_fit_end)
    slope, intercept = np.polyfit(
        train.loc[fit_mask, "temp"],
        train.loc[fit_mask, "atemp"],
        1,
    )
    audit_info["atemp_repair_fit_end"] = atemp_fit_end
    audit_info["atemp_repair_slope"] = round(float(slope), 5)
    audit_info["atemp_repair_intercept"] = round(float(intercept), 5)
    train.loc[atemp_anom_train, "atemp"] = np.clip(
        slope * train.loc[atemp_anom_train, "temp"] + intercept, 0.0, 1.0
    )
    atemp_anom_test = (test["temp"] - test["atemp"]).abs() > 0.25
    if atemp_anom_test.any():
        test.loc[atemp_anom_test, "atemp"] = np.clip(
            slope * test.loc[atemp_anom_test, "temp"] + intercept, 0.0, 1.0
        )

    audit_info["train_severe_storm_post_clean"] = int(
        ((train["weathersit"] >= 3) & (train["hum"] >= 0.85) & (train["windspeed"] >= 0.35)).sum()
    )
    audit_info["train_windspeed_zero_rows"] = int((train["windspeed"] == 0.0).sum())
    audit_info["test_windspeed_zero_rows"] = int((test["windspeed"] == 0.0).sum())
    audit_info["station_load_corr_with_cnt"] = float(train["station_load"].corr(train["cnt"]))
    audit_info["test_station_load_unique"] = test["station_load"].unique().tolist()
    audit_info["train_weathersit4_rows"] = int((train["weathersit"] == 4).sum())
    audit_info["test_weathersit4_rows"] = int((test["weathersit"] == 4).sum())

    return train, test, audit_info


def add_calendar_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """基础无泄露日历、周期与同日气象上下文特征（用于 Q3 基础树模型对比）。"""
    out = df.copy()
    if "dt" not in out.columns:
        out["dt"] = pd.to_datetime(out["dteday"])

    out["dayofyear"] = out["dt"].dt.dayofyear
    out["day_of_month"] = out["dt"].dt.day
    out["days_since_start"] = (out["dt"] - pd.Timestamp("2011-01-01")).dt.days.astype(float)

    out["hr_sin"] = np.sin(2.0 * np.pi * out["hr"] / 24.0)
    out["hr_cos"] = np.cos(2.0 * np.pi * out["hr"] / 24.0)
    out["mnth_sin"] = np.sin(2.0 * np.pi * out["mnth"] / 12.0)
    out["mnth_cos"] = np.cos(2.0 * np.pi * out["mnth"] / 12.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * out["dayofyear"] / 366.0)
    out["doy_cos"] = np.cos(2.0 * np.pi * out["dayofyear"] / 366.0)

    out["is_weekend"] = out["weekday"].isin([0, 6]).astype(int)
    out["is_friday"] = (out["weekday"] == 5).astype(int)
    out["is_commute_peak"] = (
        (out["workingday"] == 1) & (out["hr"].isin(COMMUTE_PEAK_HOURS))
    ).astype(int)
    out["is_am_peak"] = ((out["workingday"] == 1) & (out["hr"].isin([7, 8, 9]))).astype(int)
    out["is_pm_peak"] = ((out["workingday"] == 1) & (out["hr"].isin([17, 18, 19]))).astype(int)
    out["hr_x_workingday"] = out["workingday"] * 24 + out["hr"]

    out["windspeed_is_zero"] = (out["windspeed"] == 0.0).astype(int)
    out["temp_hum_ratio"] = out["temp"] / (out["hum"] + 0.1)
    out["discomfort_idx"] = out["temp"] * out["hum"]
    out["bad_weather"] = (out["weathersit"] >= 3).astype(int)
    out["temp_diff_atemp"] = out["temp"] - out["atemp"]

    day_stats = out.groupby("dteday").agg(
        day_temp_mean=("temp", "mean"),
        day_temp_max=("temp", "max"),
        day_hum_mean=("hum", "mean"),
        day_wind_max=("windspeed", "max"),
        day_rain_hrs=("bad_weather", "sum"),
        day_obs_hrs=("hr", "count"),
    )
    out = out.merge(day_stats, on="dteday", how="left")
    out["temp_rel_day"] = out["temp"] - out["day_temp_mean"]
    out["is_incomplete_day"] = (out["day_obs_hrs"] < 20).astype(int)

    return out


TREE_FEATURE_COLS: List[str] = [
    "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed",
    "dayofyear", "hr_sin", "hr_cos", "mnth_sin", "mnth_cos", "doy_sin", "doy_cos",
    "is_weekend", "is_friday", "is_commute_peak", "is_am_peak", "is_pm_peak",
    "hr_x_workingday", "windspeed_is_zero", "temp_hum_ratio", "discomfort_idx",
    "bad_weather", "temp_diff_atemp",
    "day_temp_mean", "day_temp_max", "day_hum_mean", "day_wind_max",
    "day_rain_hrs", "day_obs_hrs", "temp_rel_day", "is_incomplete_day",
]

NEIGHBOR_CAL_COLS: List[str] = [
    "prev_workingday", "next_workingday", "prev_holiday", "next_holiday",
    "is_eve_of_dayoff", "is_bridge_workday", "is_xmas_period",
    "late_night_party", "evening_before_off", "night_hr_x_prev_wd", "eve_hr_x_next_wd",
]

SOLAR_DAYLIGHT_COLS: List[str] = [
    "is_dst", "solar_elevation", "is_daylight", "daylight_hours",
    "hrs_since_sunrise", "hrs_to_sunset",
]

TEMPORAL_WEATHER_COLS: List[str] = [
    "temp_lag1", "temp_lag2", "temp_lag3", "hum_lag1", "hum_lag2", "hum_lag3",
    "ws_lag1", "ws_lag2", "ws_lag3", "temp_lead1", "temp_lead2",
    "hum_lead1", "hum_lead2", "ws_lead1", "ws_lead2",
    "temp_diff_1h", "temp_diff_3h", "temp_diff_24h", "hum_diff_1h", "hum_diff_3h",
    "temp_roll3_mean", "temp_roll6_mean", "temp_roll24_mean",
    "hum_roll3_mean", "hum_roll6_mean", "wind_roll3_mean",
    "rain_past3_sum", "rain_past6_sum", "rain_next3_sum",
    "ws_past3_max", "ws_next3_max", "obs_around_12h",
    "wet_road_flag", "sustained_rain", "apparent_comfort",
]

ENHANCED_FEATURE_COLS: List[str] = (
    TREE_FEATURE_COLS + NEIGHBOR_CAL_COLS + SOLAR_DAYLIGHT_COLS + TEMPORAL_WEATHER_COLS
)

# 特征可获取性分层（用于 Q3.3 课程离线测试表 vs 真实提前 3 个月部署对照消融）
FUTURE_MISSINGNESS_COLS: List[str] = [
    "day_obs_hrs", "is_incomplete_day", "obs_around_12h",
]
FUTURE_WEATHER_COLS: List[str] = [
    "temp_lead1", "temp_lead2", "hum_lead1", "hum_lead2", "ws_lead1", "ws_lead2",
    "rain_next3_sum", "ws_next3_max",
    "day_temp_mean", "day_temp_max", "day_hum_mean", "day_wind_max", "day_rain_hrs", "temp_rel_day",
]
ENHANCED_NO_MISSINGNESS_COLS: List[str] = [
    c for c in ENHANCED_FEATURE_COLS if c not in FUTURE_MISSINGNESS_COLS
]
CAUSAL_WEATHER_CALENDAR_COLS: List[str] = [
    c for c in ENHANCED_FEATURE_COLS if c not in (FUTURE_MISSINGNESS_COLS + FUTURE_WEATHER_COLS)
]
CALENDAR_SOLAR_ONLY_COLS: List[str] = [
    "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
    "dayofyear", "hr_sin", "hr_cos", "mnth_sin", "mnth_cos", "doy_sin", "doy_cos",
    "is_weekend", "is_friday", "is_commute_peak", "is_am_peak", "is_pm_peak", "hr_x_workingday",
] + NEIGHBOR_CAL_COLS + SOLAR_DAYLIGHT_COLS

CAT_FEATURE_COLS: List[str] = [
    "hr_x_workingday", "night_hr_x_prev_wd", "eve_hr_x_next_wd", "weekday",
]


def build_enhanced_features(
    train_clean: pd.DataFrame,
    test_clean: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    严格无目标泄露的增强特征构造管道（仅使用日历与气象字段，绝不触碰 cnt/casual/registered）：
    1. 基础周期与同日气象上下文；
    2. 邻日历特征（昨/明日是否工作日或节假日、深夜/休假前夜交互、黑五与圣诞周桥接日）；
    3. 纯天文物理日照特征（华盛顿 D.C. 38.9072°N 太阳高度角、日照时长、日出/日落相对时间、夏令时）；
    4. 连续小时网格上的滞后/前瞻与滚动气象动力学（湿路面、持续降雨、停运缺测上下文）。
    """
    tr_tmp = train_clean.copy()
    te_tmp = test_clean.copy()
    tr_tmp["_is_train"] = 1
    te_tmp["_is_train"] = 0
    common_cols = [c for c in te_tmp.columns if c != "id"]
    comb = pd.concat([tr_tmp[common_cols], te_tmp[common_cols]], ignore_index=True)
    comb = add_calendar_weather_features(comb)

    # --- Block A: 邻日历特征 ---
    day_cal = comb.groupby("dt").agg(
        workingday=("workingday", "first"),
        holiday=("holiday", "first"),
        weekday=("weekday", "first"),
    ).sort_index()
    full_d = pd.date_range(day_cal.index.min(), day_cal.index.max(), freq="D")
    day_cal = day_cal.reindex(full_d)
    day_cal["weekday"] = (day_cal.index.dayofweek + 1) % 7
    day_cal["holiday"] = day_cal["holiday"].fillna(0)
    day_cal["workingday"] = day_cal["workingday"].fillna(
        ((day_cal["weekday"].isin([1, 2, 3, 4, 5])) & (day_cal["holiday"] == 0)).astype(int)
    )
    day_cal["prev_workingday"] = day_cal["workingday"].shift(1).fillna(0)
    day_cal["next_workingday"] = day_cal["workingday"].shift(-1).fillna(0)
    day_cal["prev_holiday"] = day_cal["holiday"].shift(1).fillna(0)
    day_cal["next_holiday"] = day_cal["holiday"].shift(-1).fillna(0)
    day_cal["is_eve_of_dayoff"] = (1 - day_cal["next_workingday"]).astype(int)
    day_cal["is_bridge_workday"] = (
        (day_cal["workingday"] == 1)
        & (
            ((day_cal["weekday"] == 5) & (day_cal["prev_holiday"] == 1))
            | ((day_cal["weekday"] == 1) & (day_cal["next_holiday"] == 1))
        )
    ).astype(int)
    day_cal["is_xmas_period"] = ((day_cal.index.month == 12) & (day_cal.index.day >= 23)).astype(int)
    cal_merge_cols = [
        "prev_workingday", "next_workingday", "prev_holiday", "next_holiday",
        "is_eve_of_dayoff", "is_bridge_workday", "is_xmas_period",
    ]
    comb = comb.merge(day_cal[cal_merge_cols], left_on="dt", right_index=True, how="left")
    comb["late_night_party"] = ((comb["hr"] <= 4) & (comb["prev_workingday"] == 0)).astype(int)
    comb["evening_before_off"] = ((comb["hr"] >= 19) & (comb["next_workingday"] == 0)).astype(int)
    comb["night_hr_x_prev_wd"] = comb["prev_workingday"] * 24 + comb["hr"]
    comb["eve_hr_x_next_wd"] = comb["next_workingday"] * 24 + comb["hr"]

    # --- Block B: 天文物理日照特征 (Washington D.C. 38.9072°N) ---
    lat = np.radians(38.9072)
    doy = comb["dayofyear"].to_numpy(dtype=float)
    hr = comb["hr"].to_numpy(dtype=float) + 0.5
    dt = comb["dt"]
    is_dst = (
        ((dt >= "2011-03-13") & (dt < "2011-11-06"))
        | ((dt >= "2012-03-11") & (dt < "2012-11-04"))
    ).astype(float)
    solar_hr = hr - is_dst - 0.13
    decl = np.radians(23.44) * np.sin(2.0 * np.pi * (doy - 81.0) / 365.0)
    hour_angle = np.radians(15.0 * (solar_hr - 12.0))
    sin_elev = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    solar_elev = np.degrees(np.arcsin(np.clip(sin_elev, -1.0, 1.0)))
    cos_ha0 = np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0)
    half_day_hrs = np.degrees(np.arccos(cos_ha0)) / 15.0
    sunrise_local = 12.0 - half_day_hrs + is_dst + 0.13
    sunset_local = 12.0 + half_day_hrs + is_dst + 0.13

    comb["is_dst"] = is_dst
    comb["solar_elevation"] = solar_elev
    comb["is_daylight"] = (solar_elev > -2.0).astype(float)
    comb["daylight_hours"] = 2.0 * half_day_hrs
    comb["hrs_since_sunrise"] = hr - sunrise_local
    comb["hrs_to_sunset"] = sunset_local - hr

    # --- Block C: 连续小时网格上的滞后/前瞻与滚动气象动力学 ---
    comb["dt_hr"] = comb["dt"] + pd.to_timedelta(comb["hr"], unit="h")
    w_cols = ["temp", "atemp", "hum", "windspeed", "weathersit", "bad_weather"]
    w_df = comb[["dt_hr"] + w_cols].drop_duplicates(subset=["dt_hr"]).set_index("dt_hr").sort_index()
    full_hr_idx = pd.date_range(w_df.index.min(), w_df.index.max(), freq="h")
    grid = w_df.reindex(full_hr_idx)

    gi = grid.copy()
    for c in ["temp", "atemp", "hum", "windspeed"]:
        gi[c] = gi[c].interpolate(limit=6).ffill().bfill()
    gi["weathersit"] = gi["weathersit"].ffill().bfill()
    gi["bad_weather"] = gi["bad_weather"].fillna(0.0)
    gi["obs_present"] = (~grid["temp"].isna()).astype(float)

    feat = pd.DataFrame(index=full_hr_idx)
    for lag in [1, 2, 3]:
        feat[f"temp_lag{lag}"] = gi["temp"].shift(lag)
        feat[f"hum_lag{lag}"] = gi["hum"].shift(lag)
        feat[f"ws_lag{lag}"] = gi["weathersit"].shift(lag)
    for lead in [1, 2]:
        feat[f"temp_lead{lead}"] = gi["temp"].shift(-lead)
        feat[f"hum_lead{lead}"] = gi["hum"].shift(-lead)
        feat[f"ws_lead{lead}"] = gi["weathersit"].shift(-lead)

    feat["temp_diff_1h"] = gi["temp"] - gi["temp"].shift(1)
    feat["temp_diff_3h"] = gi["temp"] - gi["temp"].shift(3)
    feat["temp_diff_24h"] = gi["temp"] - gi["temp"].shift(24)
    feat["hum_diff_1h"] = gi["hum"] - gi["hum"].shift(1)
    feat["hum_diff_3h"] = gi["hum"] - gi["hum"].shift(3)

    feat["temp_roll3_mean"] = gi["temp"].rolling(3, min_periods=1).mean()
    feat["temp_roll6_mean"] = gi["temp"].rolling(6, min_periods=1).mean()
    feat["temp_roll24_mean"] = gi["temp"].rolling(24, min_periods=1).mean()
    feat["hum_roll3_mean"] = gi["hum"].rolling(3, min_periods=1).mean()
    feat["hum_roll6_mean"] = gi["hum"].rolling(6, min_periods=1).mean()
    feat["wind_roll3_mean"] = gi["windspeed"].rolling(3, min_periods=1).mean()
    feat["rain_past3_sum"] = gi["bad_weather"].rolling(3, min_periods=1).sum()
    feat["rain_past6_sum"] = gi["bad_weather"].rolling(6, min_periods=1).sum()
    feat["rain_next3_sum"] = gi["bad_weather"].iloc[::-1].rolling(3, min_periods=1).sum().iloc[::-1]
    feat["ws_past3_max"] = gi["weathersit"].rolling(3, min_periods=1).max()
    feat["ws_next3_max"] = gi["weathersit"].iloc[::-1].rolling(3, min_periods=1).max().iloc[::-1]
    feat["obs_around_12h"] = gi["obs_present"].rolling(13, center=True, min_periods=1).sum()
    feat["wet_road_flag"] = ((gi["bad_weather"] == 0) & (feat["rain_past3_sum"] >= 1)).astype(float)
    feat["sustained_rain"] = ((gi["bad_weather"] == 1) & (gi["bad_weather"].shift(1) == 1)).astype(float)
    feat["apparent_comfort"] = gi["temp"] - 0.4 * gi["hum"] - 0.2 * gi["windspeed"]

    feat = feat.bfill().ffill()
    comb = comb.merge(feat, left_on="dt_hr", right_index=True, how="left")
    comb = comb.drop(columns=["dt_hr"])

    tr_out = comb[comb["_is_train"] == 1].drop(columns=["_is_train"]).reset_index(drop=True)
    te_out = comb[comb["_is_train"] == 0].drop(columns=["_is_train"]).reset_index(drop=True)
    for tgt in ["casual", "registered", "cnt"]:
        tr_out[tgt] = train_clean[tgt].to_numpy()
    te_out["id"] = test_clean["id"].to_numpy()
    return tr_out, te_out


def prep_categorical_df(df_in: pd.DataFrame, cols: List[str] = ENHANCED_FEATURE_COLS) -> pd.DataFrame:
    """将高信息量离散交互字段标记为 category，供 LightGBM 执行 Fisher 最优类别划分。"""
    X = df_in[cols].copy()
    for c in CAT_FEATURE_COLS:
        if c in X.columns:
            X[c] = X[c].astype("category")
    return X


def build_stage1_additive_X(
    d: pd.DataFrame,
    drift_date: str | None = None,
    include_drift: bool = False,
    ramp_days: float = 150.0,
) -> np.ndarray:
    """
    Stage-1 严格加性基模型设计矩阵（彻底消除树模型在未见 (yr=1, 新月份) 组合上的外推截断偏差）：
    - hr×workingday(48) + weekday(6) + holiday×hr(24)
    - 季节项：mnth(11) + doy 1~2 阶傅里叶基(4)（与 yr 严格加性分离！）
    - 天气非线性：weathersit(3) + temp 分段线性样条(5 knots) + temp + hum + hum^2 + windspeed
    - 成长项：2011 上半年饱和爬坡项 min(t, 150)/150 + yr 年份台阶
    - 漂移项（仅在训练集覆盖变点后激活）：post_drift + post_drift × is_commute_peak
    """
    n = len(d)
    cols = [np.ones((n, 1))]
    hr = d["hr"].to_numpy()
    wd = d["workingday"].to_numpy()
    ws = d["weathersit"].to_numpy()
    t = d["temp"].to_numpy(dtype=float)
    h = d["hum"].to_numpy(dtype=float)
    w = d["windspeed"].to_numpy(dtype=float)
    hol = d["holiday"].to_numpy()
    wday = d["weekday"].to_numpy()
    mnth = d["mnth"].to_numpy()
    doy = d["dayofyear"].to_numpy(dtype=float)

    for wv in [0, 1]:
        for hv in range(24):
            cols.append(((wd == wv) & (hr == hv)).astype(float)[:, None])
    for dv in range(1, 7):
        cols.append((wday == dv).astype(float)[:, None])
    for hv in range(24):
        cols.append(((hol == 1) & (hr == hv)).astype(float)[:, None])
    for mv in range(2, 13):
        cols.append((mnth == mv).astype(float)[:, None])
    for k in [1, 2]:
        cols.append(np.sin(2.0 * np.pi * k * doy / 366.0)[:, None])
        cols.append(np.cos(2.0 * np.pi * k * doy / 366.0)[:, None])
    for wsv in [2, 3, 4]:
        cols.append((ws == wsv).astype(float)[:, None])
    for knot in [0.2, 0.35, 0.5, 0.65, 0.8]:
        cols.append(np.maximum(0.0, t - knot)[:, None])
    cols.extend([t[:, None], h[:, None], (h ** 2)[:, None], w[:, None]])

    t_days = d["days_since_start"].to_numpy(dtype=float)
    ramp_2011 = np.minimum(t_days, ramp_days) / ramp_days
    yr = d["yr"].to_numpy(dtype=float)
    cols.append(ramp_2011[:, None])
    cols.append(yr[:, None])

    if include_drift and drift_date is not None:
        post = (d["dteday"].to_numpy() >= drift_date).astype(float)
        is_pk = d["is_commute_peak"].to_numpy(dtype=float)
        cols.append(post[:, None])
        cols.append((post * is_pk)[:, None])

    return np.hstack(cols)


def fit_stage1_additive(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    target_col: str,
    drift_date: str | None = "2012-08-11",
    use_drift: bool = False,
    ridge_alpha: float = 10.0,
    ramp_days: float = 150.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """拟合 Stage-1 加性岭回归模型，返回 (y_tr_log, base_tr_log, base_va_log, coef_info)。"""
    X1_tr = build_stage1_additive_X(tr, drift_date=drift_date, include_drift=use_drift, ramp_days=ramp_days)
    X1_va = build_stage1_additive_X(va, drift_date=drift_date, include_drift=use_drift, ramp_days=ramp_days)
    reg = np.eye(X1_tr.shape[1], dtype=float)
    reg[0, 0] = 0.0
    y_tr = np.log1p(tr[target_col].to_numpy(dtype=float))
    w1 = np.linalg.solve(X1_tr.T @ X1_tr + ridge_alpha * reg, X1_tr.T @ y_tr)
    info = {
        "used_drift": bool(use_drift),
        "drift_base_log": round(float(w1[-2]), 4) if use_drift else 0.0,
        "drift_peak_extra_log": round(float(w1[-1]), 4) if use_drift else 0.0,
    }
    return y_tr, X1_tr @ w1, X1_va @ w1, info


def predict_super_ensemble_log(
    tr: pd.DataFrame,
    va: pd.DataFrame,
    drift_date: str = "2012-08-11",
    enable_drift: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """
    调优后的 7 模型多族异构“加性趋势-残差 Boosting/Bagging”超集集成（返回 log1p(cnt) 预测与元信息）：
      - Stage-1：无泄露加性成长+季节（+ 变点后漂移阶跃，其中分解版仅对 registered 施加漂移项）
      - Stage-2：在 90 维增强特征（基础 + 邻日历 + 天文日照 + 连续网格气象动力学）上融合 4 大模型族、2 种损失函数、2 种目标范式：
          1. Direct LGBM-ExtraTrees (数值切分, 2-seed)      [w=0.16]
          2. Direct LGBM-Huber + CatOpt (抗异常值, 2-seed)  [w=0.20]
          3. Direct LGBM-L2 + CatOpt (类别最优划分, 2-seed) [w=0.12]
          4. Direct HGBR + Categorical                      [w=0.12]
          5. Direct ExtraTreesRegressor (纯随机森林装袋)    [w=0.08]
          6. Decomp (casual+reg) LGBM-ExtraTrees (数值)     [w=0.14]
          7. Decomp (casual+reg) LGBM-Huber + CatOpt        [w=0.18]
    """
    has_post = bool(enable_drift and (drift_date is not None) and int((tr["dteday"] >= drift_date).sum()) >= 120)
    X_tr_num = tr[ENHANCED_FEATURE_COLS]
    X_va_num = va[ENHANCED_FEATURE_COLS]
    X_tr_cat = prep_categorical_df(tr)
    X_va_cat = prep_categorical_df(va)

    y_cnt, b_cnt_tr, b_cnt_va, info_cnt = fit_stage1_additive(tr, va, "cnt", drift_date, use_drift=has_post)
    y_cas, b_cas_tr, b_cas_va, _ = fit_stage1_additive(tr, va, "casual", drift_date, use_drift=False)
    y_reg, b_reg_tr, b_reg_va, info_reg = fit_stage1_additive(tr, va, "registered", drift_date, use_drift=has_post)
    r_cnt, r_cas, r_reg = y_cnt - b_cnt_tr, y_cas - b_cas_tr, y_reg - b_reg_tr

    def _bag_lgb(Xtr, r, Xva, seeds, **kw) -> np.ndarray:
        preds = []
        for s in seeds:
            m = deterministic_lgb(random_state=s, **kw)
            m.fit(Xtr, r)
            preds.append(m.predict(Xva))
        return np.mean(preds, axis=0)

    et_num_kw = dict(
        extra_trees=True, n_estimators=750, learning_rate=0.03, num_leaves=45,
        min_child_samples=18, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=0.2, reg_lambda=2.0,
    )
    hub_cat_kw = dict(
        objective="huber", alpha=0.55, n_estimators=600, learning_rate=0.035, num_leaves=31,
        min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=0.2, reg_lambda=1.5, cat_smooth=20.0,
    )
    l2_cat_kw = dict(
        n_estimators=550, learning_rate=0.035, num_leaves=31,
        min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=0.25, reg_lambda=1.8, cat_smooth=20.0,
    )

    parts: Dict[str, np.ndarray] = {}
    parts["D_LGBM_ET_Num"] = np.clip(b_cnt_va + _bag_lgb(X_tr_num, r_cnt, X_va_num, [SEED, SEED + 17], **et_num_kw), 0.0, None)
    parts["D_LGBM_Hub_Cat"] = np.clip(b_cnt_va + _bag_lgb(X_tr_cat, r_cnt, X_va_cat, [SEED, SEED + 17], **hub_cat_kw), 0.0, None)
    parts["D_LGBM_L2_Cat"] = np.clip(b_cnt_va + _bag_lgb(X_tr_cat, r_cnt, X_va_cat, [SEED, SEED + 17], **l2_cat_kw), 0.0, None)

    cat_idx = [ENHANCED_FEATURE_COLS.index(c) for c in CAT_FEATURE_COLS]
    hgbr = HistGradientBoostingRegressor(
        max_iter=450, learning_rate=0.035, max_leaf_nodes=31, min_samples_leaf=22,
        l2_regularization=2.0, max_features=0.75, categorical_features=cat_idx, random_state=SEED,
    ).fit(X_tr_num, r_cnt)
    parts["D_HGBR_Cat"] = np.clip(b_cnt_va + hgbr.predict(X_va_num), 0.0, None)

    et_bag = ExtraTreesRegressor(
        n_estimators=220, max_depth=22, min_samples_leaf=4, max_features=0.65, n_jobs=N_JOBS, random_state=SEED,
    ).fit(X_tr_num, r_cnt)
    parts["D_ExtraTreesBag"] = np.clip(b_cnt_va + et_bag.predict(X_va_num), 0.0, None)

    # 分解模型（对 casual 与 registered 独立建模；+0.015 为基于 Q4.3 2012-07~09 经验偏置 -0.02861 取保守半缩的经验修正；
    # 漂移项设定：直接 cnt 模型与分解分支中的 registered 启用漂移项，分解分支中的 casual 关闭漂移项）
    pc_et = np.clip(b_cas_va + _bag_lgb(X_tr_num, r_cas, X_va_num, [SEED, SEED + 17], **et_num_kw), 0.0, None)
    pr_et = np.clip(b_reg_va + _bag_lgb(X_tr_num, r_reg, X_va_num, [SEED, SEED + 17], **et_num_kw), 0.0, None)
    parts["C_Decomp_ET_Num"] = np.log1p(np.expm1(pc_et) + np.expm1(pr_et)) + 0.015

    pc_hb = np.clip(b_cas_va + _bag_lgb(X_tr_cat, r_cas, X_va_cat, [SEED, SEED + 17], **hub_cat_kw), 0.0, None)
    pr_hb = np.clip(b_reg_va + _bag_lgb(X_tr_cat, r_reg, X_va_cat, [SEED, SEED + 17], **hub_cat_kw), 0.0, None)
    parts["C_Decomp_Hub_Cat"] = np.log1p(np.expm1(pc_hb) + np.expm1(pr_hb)) + 0.015

    weights = {
        "D_LGBM_ET_Num": 0.16,
        "D_LGBM_Hub_Cat": 0.20,
        "D_LGBM_L2_Cat": 0.12,
        "D_HGBR_Cat": 0.12,
        "D_ExtraTreesBag": 0.08,
        "C_Decomp_ET_Num": 0.14,
        "C_Decomp_Hub_Cat": 0.18,
    }
    ens_log = sum(weights[k] * parts[k] for k in weights)
    meta = {
        "weights": weights,
        "drift_date_used": drift_date if has_post else None,
        "stage1_cnt_drift": info_cnt,
        "stage1_reg_drift": info_reg,
        "n_features": len(ENHANCED_FEATURE_COLS),
    }
    return np.clip(ens_log, 0.0, None), meta


def update_summary(section: str, data: Dict) -> None:
    """增量写入实验核心指标汇总 JSON。"""
    ensure_dirs()
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {}
    summary[section] = data
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
