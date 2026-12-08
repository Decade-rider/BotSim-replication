"""Reproduce paper Figures 3, 4 and 5 from Mesa runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from botsim.params import EXPERIMENT_NAMES
from scripts.threshold_scan import MAJORITY, SEEDS, THRESHOLDS, scan

ALL_BAD = "all_bad_tick"
LABELS = ("坏机器人", "纠错机器人", "好机器人")
COLORS = ("#bd3737", "#287648", "#2864a5")
MARKERS = ("o", "^", "s")


def batch_files(folder):
    for suffix in ("", "_random"):
        files = [folder / f"{name}{suffix}.csv" for name in EXPERIMENT_NAMES]
        if all(path.is_file() for path in files):
            return files
    return []


def load_batch(folder):
    if folder is None:
        for candidate in sorted((ROOT / "outputs/runs").glob("*"), reverse=True):
            if batch_files(candidate):
                folder = candidate
                break
    if folder is None or not batch_files(folder):
        raise ValueError("需要同一批次的五个实验 CSV，请指定 --run-dir。")
    frames = [pd.read_csv(path) for path in batch_files(folder)]
    # Historical loose CSVs can come from different model versions and scales.
    if any("stop_reason" not in f or f.empty for f in frames):
        raise ValueError("请选择批量入口生成的批次目录，其中每份 CSV 都应有停止原因。")
    return folder, frames


def batch_caption(frames):
    populations = sorted({v for f in frames for v in f.n_h.unique()})
    reps = sorted({v for f in frames for v in f.groupby(["alpha1", "alpha2", "alpha3"]).size()})
    limits = sorted({v for f in frames for v in f.max_ticks.unique()})
    return ("人类数 " + "/".join(map(str, populations)) + "，每档重复 " + "/".join(map(str, reps))
            + " 次，观察上限 " + "/".join(map(str, limits)) + " tick")


def save(fig, folder, name):
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=350)
    plt.close(fig)


def trend(ax, x, means, color, marker, label):
    """Show measured points and a descriptive cubic; leave unreached doses as gaps."""
    x, y = np.asarray(x), np.asarray(means)
    # An open triangle remains visible when a correction-bot point coincides
    # with a good-bot square at exactly the same data coordinates.
    if marker == "^":
        ax.scatter(x, y, facecolors="none", edgecolors=color, marker=marker,
                   s=74, linewidths=1.2, label=label, zorder=4)
    else:
        ax.scatter(x, y, c=color, marker=marker, s=18, label=label, zorder=3)
    valid = np.flatnonzero(np.isfinite(y))
    for part in np.split(valid, np.where(np.diff(valid) != 1)[0] + 1):
        if len(part) >= 2:
            curve = np.polynomial.Polynomial.fit(x[part], y[part], min(3, len(part)-1))
            grid = np.linspace(x[part[0]], x[part[-1]], 100)
            ax.plot(grid, curve(grid), color=color, lw=1.3)


def figure3(frames, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.8), sharex=True, layout="constrained")
    axes[0].set_xticks(np.linspace(0, 1, 6))
    axes[0].set_xlim(0, 1)
    tables = []
    for ax, metric, title in zip(axes, (MAJORITY, ALL_BAD), ("(a) 坏状态人类首次过半", "(b) 全部人类首次转坏")):
        absent = []
        for i, frame in enumerate(frames[:3]):
            alpha = f"alpha{i+1}"
            visible = frame.loc[frame[alpha].between(0, 1)]
            stats = visible.groupby(alpha)[metric].agg(["mean", "count", "size"])
            trend(ax, stats.index, stats["mean"], COLORS[i], MARKERS[i], LABELS[i])
            tables.append(stats.rename_axis("alpha").reset_index().assign(experiment=i+1, metric=metric))
            if not stats["count"].sum():
                absent.append(f"{LABELS[i]}：0/{len(visible)} 次达到终点")
        if len(absent) == 3:
            ax.text(0.5, 0.5, "本批次均未达到该终点", transform=ax.transAxes, ha="center")
        elif absent:
            ax.text(.98, .98, "\n".join(absent), transform=ax.transAxes, ha="right", va="top",
                    fontsize=8, bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
        ax.set(title=title, xlabel=r"实验设定比例 $\alpha$", ylabel="平均时间（tick）")
        ax.grid(axis="y", alpha=.25)
    caption = batch_caption(frames[:3])
    if all(frame["placement"].eq("random").all() for frame in frames[:3]):
        caption = "随机放置，" + caption
    elif all(frame["placement"].eq("clustered").all() for frame in frames[:3]):
        caption = "集中放置，" + caption
    fig.suptitle(caption, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    pd.concat(tables, ignore_index=True).to_csv(out / "figure3_means.csv", index=False)
    save(fig, out, "figure3")


def design_matrix(b, d):
    return np.column_stack((np.ones(b.size), b, d, b*d, b*b, d*d))


def figure4(frames, out, *, paper_range=False):
    panels = [(3, "alpha2", "Info-Correction Bots")]
    if len(frames) >= 5:
        panels.insert(0, (4, "alpha3", "Good Bots"))
    fig = plt.figure(figsize=(5.2 * len(panels), 5.1), layout="constrained")
    axes = fig.subplots(1, len(panels), subplot_kw={"projection": "3d"}, squeeze=False)[0]
    fitted, tables, coefficients = [], [], []
    for ax, (index, defender, bot_type) in zip(axes, panels):
        frame = frames[index]
        if paper_range:
            frame = frame.loc[frame.alpha1 <= 1.0]
        table = frame.groupby(["alpha1", defender])[MAJORITY].agg(["mean", "count", "size"]).reset_index()
        tables.append(table.rename(columns={defender: "defender_ratio"}).assign(experiment=index+1))
        points = table.dropna(subset=["mean"])
        b, d, y = (points[k].to_numpy() for k in ("alpha1", defender, "mean"))
        ax.set(xlabel="Proportion of Bad Bots", ylabel=f"Proportion of {bot_type}",
               zlabel="Time to Bad Humans Majority", title=f"Bad Bots vs {bot_type}",
               xlim=(frame.alpha1.min(), frame.alpha1.max()),
               ylim=(frame[defender].min(), frame[defender].max()))
        ax.set_box_aspect(None, zoom=.85)
        ax.view_init(elev=25, azim=-65)
        if b.size:
            ax.scatter(b, d, y, color="black", s=5, alpha=.65)
        X = design_matrix(b, d)
        if len(points) < 6 or np.linalg.matrix_rank(X) < 6:
            ax.text2D(.5, .76, "可用条件不足以拟合二次曲面", transform=ax.transAxes, ha="center", fontsize=9)
            continue
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        coefficients.append([index+1, *beta])
        B, D = np.meshgrid(np.linspace(b.min(), b.max(), 55), np.linspace(d.min(), d.max(), 55))
        Z = (design_matrix(B.ravel(), D.ravel()) @ beta).reshape(B.shape)
        outside = mtri.Triangulation(b, d).get_trifinder()(B, D) < 0
        Z[outside] = np.nan
        fitted.append((ax, B, D, Z))
    if fitted:
        lo = min(np.nanmin(z) for _, _, _, z in fitted)
        hi = max(np.nanmax(z) for _, _, _, z in fitted)
        norm = Normalize(lo, hi if hi > lo else lo + 1)
        for ax, b, d, z in fitted:
            ax.plot_surface(b, d, z, cmap="coolwarm", norm=norm, alpha=.65, linewidth=0)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="coolwarm"), ax=list(axes),
                     shrink=.7, pad=.06, label="Time to Bad Humans Majority")
    fig.suptitle(batch_caption(frames[3:]), fontsize=10)
    name = "figure4_paper_range" if paper_range else "figure4"
    if len(panels) == 1:
        name = "figure4_exp4_only"
    pd.concat(tables, ignore_index=True).to_csv(out / f"{name}_means.csv", index=False)
    pd.DataFrame(coefficients, columns=["experiment","intercept","bad","defender","interaction","bad_sq","defender_sq"]).to_csv(out / f"{name}_coefficients.csv", index=False)
    save(fig, out, name)


def figure5(out, raw):
    data = pd.read_csv(raw)
    expected = pd.MultiIndex.from_product([THRESHOLDS, SEEDS], names=["threshold", "seed"])
    if not data.set_index(["threshold", "seed"]).sort_index().index.equals(expected):
        raise ValueError(f"阈值扫描文件与 10 档 × 15 个种子不符：{raw}")
    stats = data.groupby("threshold")[MAJORITY].agg(["mean", "count", "size"])
    stats.to_csv(out / "figure5_means.csv")
    fig, ax = plt.subplots(figsize=(5, 3.4), layout="constrained")
    trend(ax, stats.index, stats["mean"], COLORS[0], "o", "阈值组均值")
    ax.set(xlabel="人类状态转换阈值 t", ylabel="首次过半平均时间（tick）",
           xticks=stats.index, title="1,000 名人类，200 个坏机器人，每档 15 次")
    ax.grid(alpha=.25)
    save(fig, out, "figure5")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="默认选择 outputs/runs 中最新的完整五实验批次")
    parser.add_argument("--figure3-only", action="store_true", help="从指定批次的前三项实验 CSV 重绘图 3")
    parser.add_argument("--output-dir", type=Path, help="图片、条件均值等输出目录")
    parser.add_argument("--processes", type=int, help="首次阈值扫描的并行进程数")
    args = parser.parse_args()
    if args.processes is not None and args.processes < 1:
        parser.error("--processes 必须为正整数")
    if args.figure3_only:
        if args.run_dir is None:
            parser.error("--figure3-only 需要 --run-dir 指定实验 1–3 的输入目录")
        frames = [pd.read_csv(args.run_dir / f"{name}.csv") for name in EXPERIMENT_NAMES[:3]]
        out = args.output_dir or args.run_dir / "paper_figures"
        out.mkdir(parents=True, exist_ok=True)
        with plt.rc_context({"pdf.fonttype": 42, "font.size": 10, "axes.titlesize": 11}):
            figure3(frames, out)
        print(f"Figure 3: {out.resolve()}")
        return
    folder, frames = load_batch(args.run_dir)
    out = args.output_dir or folder / "paper_figures"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Figures 3 and 4 input: {folder.resolve()}", flush=True)
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 10, "axes.titlesize": 11}):
        figure3(frames, out)
        figure4(frames, out)
        figure4(frames, out, paper_range=True)
        raw = scan(args.processes)
        figure5(out, raw)
    print(f"Figure 5 raw: {raw}\nFigures: {out.resolve()}")


if __name__ == "__main__":
    main()
