"""分析 BotSim 实验 CSV：计算每个条件的均值/标准差，与论文表 3 对比，
并生成论文风格的图形。

示例：
    uv run python scripts/analyze.py --experiment exp1_vary_bad_bots
    uv run python scripts/analyze.py --experiment all
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 确保中文输出使用 UTF-8 编码（兼容 Windows 控制台与管道捕获）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
FIG_DIR = OUT_DIR / "figures"

#: 论文表 3 的参考值：(坏人类多数 均值, 标准差) / (全员变坏 均值, 标准差)
PAPER_REF = {
    "exp1_vary_bad_bots": {"majority": (13.51, 1.07), "all_bad": (22.82, 2.26)},
    "exp2_vary_ic_bots": {"majority": (17.85, 2.27), "all_bad": (24.73, 1.18)},
    "exp3_vary_good_bots": {"majority": (18.52, 4.86), "all_bad": (27.06, 2.84)},
    "exp4_sweep_bad_ic": {"majority": (17.73, 3.62), "all_bad": None},  # 论文为 DNC
    "exp5_sweep_bad_good": {"majority": (17.55, 3.32), "all_bad": None},  # 论文为 DNC
}

# 指标列的显示名称（键为数据列名，保持英文）
METRIC_LABELS = {
    "bad_human_majority_tick": "坏人类多数（Bad Humans Majority）",
    "all_bad_tick": "全员变坏（All Bad Humans）",
}

#: 指标列名 -> PAPER_REF 中的键
METRIC_REF_KEYS = {
    "bad_human_majority_tick": "majority",
    "all_bad_tick": "all_bad",
}


def load_experiment(name: str) -> pd.DataFrame:
    path = OUT_DIR / f"{name}.csv"
    if not path.exists():
        path = OUT_DIR / f"{name}_random.csv"
    if not path.exists():
        raise FileNotFoundError(f"未找到 {path}；请先运行 scripts/run_experiments.py")
    return pd.read_csv(path)


def summarize(df: pd.DataFrame, xvar: str) -> pd.DataFrame:
    """按 xvar 汇总两个结果指标的均值/标准差，以及 DNC 次数。"""
    rows = []
    for x, g in df.groupby(xvar):
        rows.append({
            xvar: x,
            "reps": len(g),
            "majority_mean": g["bad_human_majority_tick"].mean(),
            "majority_sd": g["bad_human_majority_tick"].std(ddof=1),
            "all_bad_mean": g["all_bad_tick"].dropna().mean(),
            "all_bad_sd": g["all_bad_tick"].dropna().std(ddof=1),
            "dnc": int(g["all_bad_tick"].isna().sum()),
        })
    return pd.DataFrame(rows).sort_values(xvar)


def compare_paper(name: str, df: pd.DataFrame) -> None:
    ref = PAPER_REF.get(name)
    print("\n" + "=" * 70)
    counts = df.groupby(["alpha1", "alpha2", "alpha3"]).size()
    reps = str(counts.min()) if counts.min() == counts.max() else f"{counts.min()}–{counts.max()}"
    print(f"实验：{name}（{len(counts)} 个条件，每条件 {reps} 次重复）")
    print("=" * 70)
    for metric in ["bad_human_majority_tick", "all_bad_tick"]:
        vals = df[metric].dropna()
        missing = df[metric].isna()
        if "stop_reason" in df:
            early = df["stop_reason"].eq("message_budget")
            missing_label = f"到截止未达={int((missing & ~early).sum())} 预算提前停止未达={int((missing & early).sum())}"
        else:
            missing_label = f"未观测到={int(missing.sum())}"
        mine = f"{vals.mean():.2f} +/- {vals.std(ddof=1):.2f}" if len(vals) else "n/a"
        ref_val = ref.get(METRIC_REF_KEYS[metric]) if ref else None
        if ref_val:
            paper = f"{ref_val[0]:.2f} +/- {ref_val[1]:.2f}"
        else:
            paper = "论文为 DNC"
        print(f"  {METRIC_LABELS[metric]:<34} 本模型={mine:<18} 论文={paper:<18} {missing_label}")


def plot_single_variation(name: str, xvar: str, summ: pd.DataFrame) -> None:
    """论文 Figure 'single_variation'：达到多数/全员变坏的平均 tick 随 x 变化。"""
    fig, ax = plt.subplots(figsize=(7, 5))
    x = summ[xvar]
    ax.errorbar(x, summ["majority_mean"], yerr=summ["majority_sd"], marker="o",
                capsize=3, label="坏人类多数")
    ax.errorbar(x, summ["all_bad_mean"], yerr=summ["all_bad_sd"], marker="s",
                capsize=3, label="全员变坏")
    ax.set_xlabel(xvar)
    ax.set_ylabel("平均 tick 数")
    ax.set_title(f"{name}：达到结果的时间随 {xvar} 的变化")
    ax.legend()
    ax.grid(alpha=0.3)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{name}_single_variation.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  图形 -> {out}")


def plot_response_surface(name: str, xvar: str, yvar: str, df: pd.DataFrame) -> None:
    """论文 Figure 'response_curves'：两个扫描变量上的“坏人类多数平均 tick”曲面。"""
    piv = df.groupby([yvar, xvar])["bad_human_majority_tick"].mean().unstack()
    X, Y = np.meshgrid(piv.columns.values, piv.index.values)
    Z = piv.values
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.9)
    ax.set_xlabel(xvar)
    ax.set_ylabel(yvar)
    ax.set_zlabel("到达坏人类多数的平均 tick 数")
    ax.set_title(f"{name}：响应曲面")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{name}_response_surface.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  图形 -> {out}")


def analyze(name: str) -> None:
    df = load_experiment(name)
    compare_paper(name, df)
    if name == "exp1_vary_bad_bots":
        summ = summarize(df, "alpha1")
        plot_single_variation(name, "alpha1", summ)
    elif name == "exp2_vary_ic_bots":
        summ = summarize(df, "alpha2")
        plot_single_variation(name, "alpha2", summ)
    elif name == "exp3_vary_good_bots":
        summ = summarize(df, "alpha3")
        plot_single_variation(name, "alpha3", summ)
    elif name == "exp4_sweep_bad_ic":
        plot_response_surface(name, "alpha1", "alpha2", df)
    elif name == "exp5_sweep_bad_good":
        plot_response_surface(name, "alpha1", "alpha3", df)
    else:
        raise ValueError(name)


def main() -> None:
    global OUT_DIR, FIG_DIR
    parser = argparse.ArgumentParser(description="分析 BotSim 实验 CSV。")
    parser.add_argument("--experiment", default="all", help="实验名称或 'all'")
    parser.add_argument("--run-dir", type=Path, default=OUT_DIR, help="要分析的批次目录")
    args = parser.parse_args()
    OUT_DIR = args.run_dir
    FIG_DIR = OUT_DIR / "figures"

    from botsim.params import EXPERIMENTS

    if args.experiment == "all":
        for name in EXPERIMENTS:
            if any((OUT_DIR / f"{name}{suffix}.csv").exists() for suffix in ("", "_random")):
                analyze(name)
            else:
                print(f"跳过 {name}：暂无 CSV", flush=True)
    else:
        analyze(args.experiment)


if __name__ == "__main__":
    main()
