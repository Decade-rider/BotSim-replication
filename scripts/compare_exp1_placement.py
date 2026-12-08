"""Summarize paired experiment 1 runs against digitized points in the paper."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "exp1_placement"
NAME = "exp1_vary_bad_bots"
METRICS = ("bad_human_majority_tick", "all_bad_tick")
DOSES = np.arange(1, 11) / 10
SEEDS = [1000 * n + 1 for n in range(1, 16)]

# Red marker centres (y pixels from the top of images/single_variation_3.png,
# 1690 x 558). At 0.6 in the right panel, green ink crosses the red marker.
# At 0.1 neither panel has an identifiable red marker.
LEFT_Y = np.array([np.nan, 421, 446.5, 402, 471.5, 377, 471.5, 484, 440, 415])
RIGHT_Y = np.array([np.nan, 281.5, 438.5, 211.5, 438.5, 264.5, 482.5, 456, 377.5, 438.5])
# Axis gridlines: (y=484, tick=12) to (42, 26) and (500, 20) to (63, 30).
PAPER = {
    METRICS[0]: np.round(12 + (484 - LEFT_Y) * 14 / (484 - 42), 1),
    METRICS[1]: np.round(20 + (500 - RIGHT_Y) * 10 / (500 - 63), 1),
}


def main():
    runs = pd.concat([pd.read_csv(OUT / f"{NAME}{suffix}.csv") for suffix in ("", "_random")])
    expected = pd.MultiIndex.from_product([["clustered", "random"], DOSES, SEEDS],
                                          names=["placement", "alpha1", "seed"])
    runs = runs.set_index(expected.names).sort_index()
    if not runs.index.equals(expected) or not (runs.n_h.eq(1000) & runs.alpha2.eq(0) & runs.alpha3.eq(0)).all():
        raise ValueError("Expected two matched sets of 150 baseline runs.")
    if not (runs.all_bad_tick.eq(runs.Step) | (runs.all_bad_tick.isna() & runs.Step.eq(100))).all():
        raise ValueError("Unexpected stopping condition.")
    if not runs.n_h.eq(runs.n_bad_humans + runs.n_good_humans).all():
        raise ValueError("Terminal human counts disagree with the population.")
    if not runs.n_bad_humans.eq(runs.n_h).equals(runs.all_bad_tick.notna()):
        raise ValueError("Terminal human states disagree with the all-bad outcome.")
    grouped = runs.groupby(["placement", "alpha1"])
    table = pd.DataFrame(index=pd.Index(DOSES, name="alpha1"))
    matplotlib.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.55), sharex=True, layout="constrained")
    for metric, ax, title in zip(METRICS, axes, ("(a) 坏状态人类首次过半", "(b) 全部人类首次转坏")):
        short = "majority" if metric == METRICS[0] else "all_bad"
        paper = table[f"{short}_paper_approx"] = PAPER[metric]
        ax.plot(DOSES, paper, color="#262626", ls=":", marker="s", ms=4, label="论文图 3（读图近似）")
        for placement, color, marker, style, label in (
            ("clustered", "#14739C", "o", "-", "集中放置"),
            ("random", "#AF502D", "^", "--", "随机放置"),
        ):
            stats = grouped[metric].agg(["mean", "std", "count"]).loc[placement]
            for col in stats:
                table[f"{short}_{placement}_{col}"] = stats[col]
            diff = stats["mean"] - paper
            table[f"{short}_{placement}_minus_paper"] = diff
            ax.plot(DOSES, stats["mean"], color=color, ls=style, marker=marker, ms=4, label=label)
            print(short, placement, "pooled mean", runs.loc[placement, metric].mean(),
                  "digitized MAE", diff.abs().mean(), "max abs", diff.abs().max())
        paired = runs[metric].unstack("placement")
        table[f"{short}_random_minus_clustered"] = (paired.random - paired.clustered).groupby("alpha1").mean()
        ax.set(title=title, xlabel="坏机器人数 / 人类数", xticks=DOSES)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_ylabel("平均时间（tick）")
        ax.grid(axis="y", color="0.87", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    table.to_csv(OUT / "comparison.csv", float_format="%.4f")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"comparison.{ext}", dpi=350)
    plt.close(fig)
    print(table.filter(regex="approx|_mean$").round(2).to_string())


if __name__ == "__main__":
    main()
