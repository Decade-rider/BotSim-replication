import csv
from collections import Counter
from pathlib import Path
from statistics import mean

NEW = Path(__file__).resolve().parent
ROOT = NEW.parent
EXP2 = "exp2_vary_ic_bots.csv"


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def summarize(rows, version):
    result = {}
    for metric in ("bad_human_majority_tick", "all_bad_tick"):
        observed = [int(row[metric]) for row in rows if row[metric]]
        result[f"{version}_{metric}_events"] = len(observed)
        result[f"{version}_{metric}_mean"] = round(mean(observed), 5) if observed else ""
    return result


def paired_key(row):
    return float(row["alpha2"]), int(row["seed"])


all_results = []
report = ["# 纠错机器人停止原创后的实验 2", "",
          "两种放置各运行 15 档、每档 15 个种子。实验 1、3 复用对应批次。",
          "耗时为本批首个仿真任务提交至最后一个任务完成的墙钟时间，包括进程启动和调度，不含绘图。", "",
          "| 放置 | 运行数 | 修正前过半均值 | 修正后过半均值 | 修正前全坏次数 | 修正后全坏次数 | 并行耗时 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
for placement, source in (("clustered", "20261206_formal"), ("random", "20261207_random_exp1_3")):
    old_dir, new_dir = ROOT / source, NEW / placement
    for filename in ("exp1_vary_bad_bots.csv", "exp3_vary_good_bots.csv"):
        assert (new_dir / filename).read_bytes() == (old_dir / filename).read_bytes()
    before, after = read(old_dir / EXP2), read(new_dir / EXP2)
    old = {paired_key(row): row for row in before}
    assert len(before) == len(after) == len(old) == 225
    assert Counter(map(paired_key, before)) == Counter(map(paired_key, after))
    timings = read(new_dir / "provenance" / "formal_cpu_timings.csv")
    assert Counter(map(paired_key, timings)) == Counter(map(paired_key, after))
    elapsed = max(float(r["finished_unix"]) for r in timings) - min(float(r["started_unix"]) for r in timings)
    minutes, seconds = divmod(round(elapsed), 60)
    print(placement, "wall seconds:", round(elapsed, 2))
    for row in after:
        peer = old[paired_key(row)]
        for k in ("seed", "n_h", "placement", "alpha1", "alpha2", "alpha3", "max_ticks", "ws_k",
                  "network_p", "topology", "threshold", "p_g", "p_c", "p_p", "flip_rule",
                  "flip_resets_counts", "flip_oneway", "propagate_mode", "msg_budget"):
            assert peer[k] == row[k], (k, peer, row)
        assert row["ic_generates_originals"] == "False" and row["placement"] == placement
    doses = sorted({float(row["alpha2"]) for row in after})
    assert doses == [i / 10 for i in range(1, 16)]
    for dose in [None, *doses]:
        groups = [[r for r in data if dose is None or float(r["alpha2"]) == dose] for data in (before, after)]
        assert len(groups[0]) == len(groups[1]) == (225 if dose is None else 15)
        result = dict(placement=placement, alpha2="all" if dose is None else dose, runs=len(groups[0]))
        result.update(summarize(groups[0], "old"), **summarize(groups[1], "corrected"))
        all_results.append(result)
        if dose is None:
            print(result)
            label = "集中" if placement == "clustered" else "随机"
            report.append(f"| {label} | 225 | {result['old_bad_human_majority_tick_mean']:.2f} | "
                          f"{result['corrected_bad_human_majority_tick_mean']:.2f} | "
                          f"{result['old_all_bad_tick_events']} | {result['corrected_all_bad_tick_events']} | "
                          f"{minutes} 分 {seconds:02d} 秒 |")
    if placement == "random":
        ablation = read(old_dir / "diagnostics/low_dose_ablation.csv")
        corrected = {paired_key(row): row for row in after}
        for case in ablation:
            if case["rule"] == "correction_only":
                row = corrected[0.1, int(case["seed"])]
                for field in ("Step", "bad_human_majority_tick", "all_bad_tick", "n_good_humans", "n_bad_humans"):
                    assert row[field] == case[field], (field, row, case)

with (NEW / "paired_comparison.csv").open("w", encoding="utf-8", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=list(all_results[0]))
    writer.writeheader()
    writer.writerows(all_results)
(NEW / "实验2对照.md").write_text("\n".join(report) + "\n", encoding="utf-8")
