"""Q1: 数据审计与探索性分析（数据质量定位 + 清洗 + 全字段统计导出 + 核心探索可视化）。"""
import config  # noqa: F401 - 优先设置单线程环境变量
from config import FIG_DIR, ensure_dirs

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import clean_datasets, load_raw_data, setup_plot_style, update_summary


def run_q1() -> dict:
    ensure_dirs()
    setup_plot_style()

    train_raw, test_raw = load_raw_data()
    train, test, audit_info = clean_datasets(train_raw, test_raw)

    # 额外统计：缺失小时、极端天气、目标一致性、清洗前后关键数值（供报告直接引用，杜绝手工抄录误差）
    train_day_hrs = train.groupby("dteday")["hr"].count()
    test_day_hrs = test.groupby("dteday")["hr"].count()
    cnt_mismatch = int((train["cnt"] != train["casual"] + train["registered"]).sum())

    audit_info["cnt_sum_mismatch_rows"] = cnt_mismatch
    audit_info["train_days_lt24h"] = int((train_day_hrs < 24).sum())
    audit_info["test_days_lt24h"] = int((test_day_hrs < 24).sum())
    audit_info["test_extreme_missing_days"] = {
        k: int(v) for k, v in test_day_hrs[test_day_hrs < 20].items()
    }
    audit_info["train_null_count"] = int(train_raw.isna().sum().sum())
    audit_info["test_null_count"] = int(test_raw.isna().sum().sum())

    # 精确导出 2012-08-17 气温范围、清洗前后均温、工作日/非工作日典型分时均值
    d0817 = train[train["dteday"] == "2012-08-17"]
    wd_hr_mean = train[train["workingday"] == 1].groupby("hr")["cnt"].mean()
    nwd_hr = train[train["workingday"] == 0]
    nwd_12_16_cnt = nwd_hr[nwd_hr["hr"].isin(range(12, 17))].groupby("hr")["cnt"].mean()
    nwd_12_16_cas = nwd_hr[nwd_hr["hr"].isin(range(12, 17))]["casual"].sum()
    nwd_12_16_tot = nwd_hr[nwd_hr["hr"].isin(range(12, 17))]["cnt"].sum()

    audit_info["exploratory_exact_stats"] = {
        "raw_train_temp_mean": round(float(train_raw["temp"].mean()), 4),
        "clean_train_temp_mean": round(float(train["temp"].mean()), 4),
        "clean_test_temp_mean": round(float(test["temp"].mean()), 4),
        "atemp_freeze_day_temp_min": round(float(d0817["temp"].min()), 4),
        "atemp_freeze_day_temp_max": round(float(d0817["temp"].max()), 4),
        "wd_peak_8h_cnt_mean": round(float(wd_hr_mean.loc[8]), 2),
        "wd_peak_17h_cnt_mean": round(float(wd_hr_mean.loc[17]), 2),
        "wd_peak_18h_cnt_mean": round(float(wd_hr_mean.loc[18]), 2),
        "non_wd_12_16_hourly_cnt_mean": {str(int(h)): round(float(v), 2) for h, v in nwd_12_16_cnt.items()},
        "non_wd_12_16_cnt_min": round(float(nwd_12_16_cnt.min()), 2),
        "non_wd_12_16_cnt_max": round(float(nwd_12_16_cnt.max()), 2),
        "non_wd_12_16_casual_share_pct": round(float(nwd_12_16_cas / nwd_12_16_tot * 100.0), 2),
    }

    # 额外导出气温分箱高位平台统计（供报告精确描述图 4）
    temp_bins_stat = pd.cut(train["temp"], bins=np.linspace(0.0, 1.0, 21))
    binned_stat = train.groupby(temp_bins_stat, observed=False).agg(
        temp_mid=("temp", "mean"), cnt_mean=("cnt", "mean"), n=("cnt", "count")
    ).dropna()
    top_bins = binned_stat.sort_values("cnt_mean", ascending=False).head(3)
    audit_info["exploratory_exact_stats"]["top_temp_bins"] = [
        {
            "interval": str(idx),
            "temp_mid_c": round(float(row["temp_mid"] * 41.0), 2),
            "cnt_mean": round(float(row["cnt_mean"]), 2),
            "n": int(row["n"]),
        }
        for idx, row in top_bins.iterrows()
    ]
    field_order = [
        "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
        "weathersit", "temp", "atemp", "hum", "windspeed",
        "station_load", "casual", "registered", "cnt",
    ]
    raw_field_stats = {}
    clean_field_stats = {}
    for col in field_order:
        s_raw = train_raw[col]
        raw_field_stats[col] = {
            "train_raw_min": round(float(s_raw.min()), 4),
            "train_raw_median": round(float(s_raw.median()), 4),
            "train_raw_mean": round(float(s_raw.mean()), 4),
            "train_raw_std": round(float(s_raw.std()), 4),
            "train_raw_max": round(float(s_raw.max()), 4),
            "test_raw_min": round(float(test_raw[col].min()), 4) if col in test_raw.columns else None,
            "test_raw_max": round(float(test_raw[col].max()), 4) if col in test_raw.columns else None,
        }
        s_cln = train[col]
        clean_field_stats[col] = {
            "train_clean_min": round(float(s_cln.min()), 4),
            "train_clean_median": round(float(s_cln.median()), 4),
            "train_clean_mean": round(float(s_cln.mean()), 4),
            "train_clean_std": round(float(s_cln.std()), 4),
            "train_clean_max": round(float(s_cln.max()), 4),
        }
    audit_info["raw_field_stats_n15333"] = raw_field_stats
    audit_info["clean_field_stats_n15211"] = clean_field_stats

    # ---------- 图 1: 数据质量问题诊断图（4 子图） ----------
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (a) temp > 1 单位异常
    raw_sorted = train_raw.drop_duplicates().copy()
    raw_sorted["dt"] = pd.to_datetime(raw_sorted["dteday"])
    sub_may = raw_sorted[(raw_sorted["dteday"] >= "2011-05-24") & (raw_sorted["dteday"] <= "2011-06-05")].sort_values(["dt", "hr"])
    ax = axes[0, 0]
    ax.plot(range(len(sub_may)), sub_may["temp"].values, color="#d62728", lw=1.3, label="原始 temp")
    ax.axhline(1.0, color="black", ls="--", lw=1.0, label="合法上界 1.0")
    ax.set_title("(a) 2011-05-27~06-01 气温未归一化异常（144 小时）")
    ax.set_xlabel("2011-05-24 至 06-05 连续小时序号")
    ax.set_ylabel("temp 值")
    ax.legend()

    # (b) station_load vs cnt 目标泄露对比
    ax = axes[0, 1]
    sample_idx = np.linspace(0, len(train) - 1, 1500, dtype=int)
    ax.scatter(train["cnt"].iloc[sample_idx], train["station_load"].iloc[sample_idx], s=8, alpha=0.4, color="#1f77b4", label=f"训练集 (r={audit_info['station_load_corr_with_cnt']:.4f})")
    ax.axhline(-1.0, color="#d62728", ls="--", lw=1.8, label="测试集 station_load 恒为 -1.0")
    ax.plot([0, 700], [0, 700], color="gray", ls=":", lw=1.0, label="y = x")
    ax.set_title("(b) station_load 目标泄露与测试集坍塌")
    ax.set_xlabel("真实租车量 cnt")
    ax.set_ylabel("station_load")
    ax.legend()

    # (c) 2011-03-10 hum == 0 传感器故障
    ax = axes[1, 0]
    sub_mar = raw_sorted[(raw_sorted["dteday"] >= "2011-03-08") & (raw_sorted["dteday"] <= "2011-03-12")].sort_values(["dt", "hr"])
    ax.plot(range(len(sub_mar)), sub_mar["hum"].values, color="#ff7f0e", lw=1.5, label="原始 hum")
    sub_mar_clean = train[(train["dteday"] >= "2011-03-08") & (train["dteday"] <= "2011-03-12")]
    ax.plot(range(len(sub_mar_clean)), sub_mar_clean["hum"].values, color="#2ca02c", ls="--", lw=1.5, label="插值修复后 hum")
    ax.set_title("(c) 2011-03-10 雨天湿度归零故障（22 小时）")
    ax.set_xlabel("2011-03-08 至 03-12 连续小时序号")
    ax.set_ylabel("hum")
    ax.legend()

    # (d) 2012-08-17 atemp 冻结异常
    ax = axes[1, 1]
    sub_aug = raw_sorted[(raw_sorted["dteday"] >= "2012-08-15") & (raw_sorted["dteday"] <= "2012-08-19")].sort_values(["dt", "hr"])
    ax.plot(range(len(sub_aug)), sub_aug["temp"].values, color="#1f77b4", lw=1.4, label="temp")
    ax.plot(range(len(sub_aug)), sub_aug["atemp"].values, color="#d62728", lw=1.4, label="原始 atemp（8-17 冻结 0.2424）")
    sub_aug_clean = train[(train["dteday"] >= "2012-08-15") & (train["dteday"] <= "2012-08-19")]
    ax.plot(range(len(sub_aug_clean)), sub_aug_clean["atemp"].values, color="#2ca02c", ls="--", lw=1.4, label="回归修复后 atemp")
    ax.set_title("(d) 2012-08-17 体感温度传感器冻结（24 小时）")
    ax.set_xlabel("2012-08-15 至 08-19 连续小时序号")
    ax.set_ylabel("归一化温度")
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "q1_data_quality_diagnostics.png")
    plt.close()

    # ---------- 图 2 (必画图 1): 小时 x 工作日/非工作日的平均租车量曲线 ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for wd, label, color in [(1, "工作日 (workingday=1)", "#1f77b4"), (0, "非工作日 (workingday=0)", "#ff7f0e")]:
        sub = train[train["workingday"] == wd]
        g_cnt = sub.groupby("hr")["cnt"].mean()
        g_reg = sub.groupby("hr")["registered"].mean()
        g_cas = sub.groupby("hr")["casual"].mean()
        axes[0].plot(g_cnt.index, g_cnt.values, marker="o", ms=4, lw=2.0, color=color, label=label)
        axes[1].plot(g_reg.index, g_reg.values, marker="o", ms=3.5, lw=1.8, color=color, label=f"{label} - registered")
        axes[1].plot(g_cas.index, g_cas.values, marker="s", ms=3.5, lw=1.6, ls="--", color=color, alpha=0.8, label=f"{label} - casual")

    axes[0].set_title("小时 × 工作日/非工作日平均总租车量 (cnt)")
    axes[0].set_xlabel("小时 (hr)")
    axes[0].set_ylabel("平均租车量")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend()

    axes[1].set_title("会员 (registered) 与非会员 (casual) 分时需求对比")
    axes[1].set_xlabel("小时 (hr)")
    axes[1].set_ylabel("平均租车量")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "q1_hourly_workingday_curve.png")
    plt.close()

    # ---------- 图 3 (必画图 2): casual 和 registered 随时间的变化趋势 ----------
    daily = train.groupby("dt")[["casual", "registered", "cnt"]].sum().reset_index()
    daily["casual_ma14"] = daily["casual"].rolling(14, min_periods=1).mean()
    daily["registered_ma14"] = daily["registered"].rolling(14, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(daily["dt"], daily["registered"], color="#1f77b4", alpha=0.22, lw=0.9)
    ax.plot(daily["dt"], daily["registered_ma14"], color="#1f77b4", lw=2.2, label="registered (14日滑动平均)")
    ax.plot(daily["dt"], daily["casual"], color="#ff7f0e", alpha=0.22, lw=0.9)
    ax.plot(daily["dt"], daily["casual_ma14"], color="#ff7f0e", lw=2.2, label="casual (14日滑动平均)")
    ax.axvline(pd.Timestamp("2012-01-01"), color="gray", ls="--", lw=1.0, label="2012 年分界")
    ax.axvspan(pd.Timestamp("2012-08-01"), pd.Timestamp("2012-09-30"), color="#d62728", alpha=0.07, label="2012-08~09 末段回落观察区")
    ax.set_title("casual 与 registered 日总租车量随时间变化趋势（2011-01 至 2012-09）")
    ax.set_xlabel("日期")
    ax.set_ylabel("日总租车量")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "q1_casual_registered_trend.png")
    plt.close()

    # ---------- 图 4 (必画图 3): 气温与租车量的关系 ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    temp_bins = pd.cut(train["temp"], bins=np.linspace(0.0, 1.0, 21))
    binned = train.groupby(temp_bins, observed=False).agg(
        temp_mid=("temp", "mean"),
        cnt_mean=("cnt", "mean"),
        reg_mean=("registered", "mean"),
        cas_mean=("casual", "mean"),
        n=("cnt", "count"),
    ).dropna()

    axes[0].scatter(train["temp"].iloc[sample_idx] * 41.0, train["cnt"].iloc[sample_idx], s=8, alpha=0.25, color="#1f77b4", label="小时样本点")
    axes[0].plot(binned["temp_mid"] * 41.0, binned["cnt_mean"], color="#d62728", lw=2.4, marker="o", ms=4, label="分箱均值")
    axes[0].set_title("气温（还原摄氏度）与小时总租车量关系")
    axes[0].set_xlabel("气温 (°C)")
    axes[0].set_ylabel("小时租车量 cnt")
    axes[0].legend()

    axes[1].plot(binned["temp_mid"] * 41.0, binned["reg_mean"], marker="o", lw=2.2, color="#1f77b4", label="registered 均值")
    axes[1].plot(binned["temp_mid"] * 41.0, binned["cas_mean"], marker="s", lw=2.2, color="#ff7f0e", label="casual 均值")
    axes[1].set_title("气温对会员与非会员需求的非线性影响")
    axes[1].set_xlabel("气温 (°C)")
    axes[1].set_ylabel("小时平均租车量")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "q1_temp_vs_demand.png")
    plt.close()

    update_summary("Q1_audit", audit_info)
    print("\n=== [Q1] 数据审计摘要 ===")
    for k, v in audit_info.items():
        if k not in ("raw_field_stats_n15333", "clean_field_stats_n15211"):
            print(f"  {k}: {v}")
    return audit_info


if __name__ == "__main__":
    run_q1()
