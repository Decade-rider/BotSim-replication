"""运行论文表 3 中的一项或全部五项 BotSim 实验，并保存逐次结果。

论文每组参数组合运行 15 次重复。为便于复现，每次重复使用不同的随机种子。
结果随着运行完成逐行写入，因此即使某个 worker 失败，已完成的
部分结果仍会保留在 CSV 中。

示例：
    uv run python scripts/run_experiments.py --experiment exp1_vary_bad_bots --reps 2 --processes 4
    uv run python scripts/run_experiments.py --experiment exp1_vary_bad_bots
    uv run python scripts/run_experiments.py --experiment all
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
import tempfile
from datetime import datetime
from statistics import mean
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 确保中文输出使用 UTF-8 编码（兼容 Windows 控制台与管道捕获）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from botsim.model import BotSimModel
from botsim.params import EXPERIMENTS, REPETITIONS
from scripts.network_options import add_network_options

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

# CSV 结果列（这些是数据列名，供 analyze.py 读取，保持英文不变）
RESULT_COLUMNS = [
    "n_h", "alpha1", "alpha2", "alpha3", "seed",
    "placement", "topology", "network_p", "ws_k", "Step", "n_good_humans", "n_bad_humans",
    "bad_human_majority_tick", "all_bad_tick", "stop_reason", "max_ticks",
    "p_g", "p_c", "p_p", "threshold", "propagate_mode", "flip_rule",
    "flip_resets_counts", "flip_oneway", "msg_budget", "ic_generates_originals",
]


def run_key(row):
    return tuple(float(row[k]) for k in ("alpha1", "alpha2", "alpha3")) + (int(row["seed"]),)


def write_sorted_runs(source: Path, destination: Path) -> None:
    """Publish a complete, numerically ordered CSV without disturbing the checkpoint."""
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = sorted(reader, key=run_key)
    temporary = tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False,
                                           encoding="utf-8", newline="")
    try:
        with temporary as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        Path(temporary.name).replace(destination)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def _run_single(params: dict) -> dict:
    """运行一次模拟（模块级函数，便于在 Windows 上被多进程序列化）。

    ``msg_budget``（可选）用于中止那些始终不收敛、不断重复传播信息的
    异常缓慢运行；单列记录这种提前停止。
    """
    params = params.copy()
    budget = params.pop("msg_budget", None)
    m = BotSimModel(**params)
    if budget is None:
        m.run()
    else:
        while m.running and m.steps < m.max_ticks and m.total_propagated < budget:
            m.step()
    reason = "all_bad" if m.all_bad_tick is not None else "max_ticks"
    if m.all_bad_tick is None and m.steps < m.max_ticks:
        reason = "message_budget"
    return {
        **{key: getattr(m, key) for key in (
            "p_g", "p_c", "p_p", "threshold", "max_ticks", "propagate_mode",
            "flip_rule", "flip_resets_counts", "flip_oneway",
        )},
        "msg_budget": budget,
        "ic_generates_originals": False,
        "stop_reason": reason,
        "n_h": m.n_h,
        "alpha1": m.alpha1,
        "alpha2": m.alpha2,
        "alpha3": m.alpha3,
        "seed": params.get("seed"),
        "placement": m.placement,
        "topology": m.topology,
        "network_p": m.network_p,
        "ws_k": m.topology_kwargs.get("k"),
        "Step": m.steps,
        "n_good_humans": m.count_humans("good"),
        "n_bad_humans": m.count_humans("bad"),
        "bad_human_majority_tick": m.bad_human_majority_tick,
        "all_bad_tick": m.all_bad_tick,
    }


def build_run_specs(exp_name: str, reps: int | None = None) -> list[dict]:
    """为每个（参数组合, 重复次数）生成一份模型 kwargs 字典。"""
    exp_params = EXPERIMENTS[exp_name]
    reps = REPETITIONS[exp_name] if reps is None else reps
    if reps < 1:
        raise ValueError("每个条件至少需要一次运行")
    sweep_keys = [k for k, v in exp_params.items() if isinstance(v, (list, tuple))]
    sweep_values = [exp_params[k] for k in sweep_keys]
    specs = []
    for combo in itertools.product(*sweep_values):
        base = exp_params.copy()
        base.update(dict(zip(sweep_keys, combo)))
        for rep in range(1, reps + 1):
            spec = dict(base)
            spec["seed"] = rep * 1000 + 1  # 每次重复使用互不相同的可复现种子
            specs.append(spec)
    return specs


def run_experiment(name: str, reps: int | None = None, processes: int | None = None,
                   max_ticks: int | None = None, n_h: int | None = None,
                   msg_budget: int | None = None, placement: str | None = None,
                   output_dir: Path = OUT_DIR, topology: str | None = None,
                   network_p: float | None = None, ws_k: int | None = None) -> Path:
    specs = build_run_specs(name, reps)
    overrides = dict(placement=placement, max_ticks=max_ticks, n_h=n_h,
                     network_p=network_p, msg_budget=msg_budget or None)
    for spec in specs:
        spec.update({k: v for k, v in overrides.items() if v is not None})
        if topology is not None and topology != spec["topology"]:
            spec.update(topology=topology, topology_kwargs={})
        if ws_k is not None and spec["topology"] == "ws":
            spec["topology_kwargs"] = {"k": ws_k}

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_random" if placement == "random" else ""
    out_path = output_dir / f"{name}{suffix}.csv"
    partial = out_path.with_suffix(".partial.csv")

    if processes is None:
        processes = min(8, os.cpu_count() or 1)
    print(f"运行 '{name}'：共 {len(specs)} 次运行，{processes} 个进程", flush=True)

    done = 0
    with partial.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        with ProcessPoolExecutor(max_workers=processes) as pool:
            futures = {pool.submit(_run_single, spec): spec for spec in specs}
            for fut in as_completed(futures):
                try:
                    writer.writerow(fut.result())
                except Exception as exc:
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError(f"{name} 运行失败，参数 {futures[fut]}") from exc
                f.flush()
                done += 1
                if done % 10 == 0 or done == len(specs):
                    print(f"  {done}/{len(specs)} 完成", flush=True)
    write_sorted_runs(partial, out_path)
    partial.unlink()
    print(f"已保存 {done} 次运行 -> {out_path}", flush=True)
    return out_path


def write_summary(paths: list[Path], output: Path) -> None:
    lines = [
        "# BotSim 实验总结", "",
        "下表统计本批次实际完成的运行。平均时间以 tick 为单位，仅对达到相应终点的运行求均值。"
        "达到步数上限和消息预算提前停止分别计数。", "",
        "| 实验 | 参数组合 | 重复/组 | 运行数 | 首次过半次数 | 平均过半时间 | 全员转坏次数 | 平均全员转坏时间 | 达到步数上限 | 消息预算提前停止 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    settings = []
    total = 0
    for path in paths:
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        total += len(rows)
        conditions = {(r["alpha1"], r["alpha2"], r["alpha3"]) for r in rows}
        metrics = []
        for key in ("bad_human_majority_tick", "all_bad_tick"):
            ticks = [int(r[key]) for r in rows if r[key] != ""]
            metrics.extend([len(ticks), f"{mean(ticks):.2f}" if ticks else "—"])
        stops = [sum(r["stop_reason"] == reason for r in rows)
                 for reason in ("max_ticks", "message_budget")]
        cells = [f"[{path.stem}]({path.name})", len(conditions), len(rows) // len(conditions),
                 len(rows), *metrics, *stops]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
        row = rows[0]
        lines_for_settings = (f"{path.stem}：人类 {row['n_h']}，最多 {row['max_ticks']} tick，"
                              f"放置 {row['placement']}，拓扑 {row['topology']}，"
                              f"网络概率 {row['network_p']}，消息预算 {row['msg_budget'] or '无限制'}。")
        settings.append(lines_for_settings)
    lines.extend(["", f"本批次实际完成 **{total:,} 次**。", "", *settings, "",
                  "## 论文表 3 的计数差异", "",
                  "正式配置保留实验 5 的 α₁＝0.1–2.0、α₃＝0.1–1.0，步长均为 0.1。"
                  "完整交叉得到 20 × 10＝200 组，每组 15 次，共 3,000 次。"
                  "论文表 3 列出 100 组、1,500 次。五项正式设计因此合计 5,175 次，"
                  "论文报告 3,675 次，相差 1,500 次。以上为正式设计，本批次执行规模见上表。"])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 BotSim 虚拟实验。")
    parser.add_argument("--experiment", choices=[*EXPERIMENTS, "all"], default="exp1_vary_bad_bots")
    parser.add_argument("--reps", type=int, help="覆盖配置中的每条件重复次数")
    parser.add_argument("--processes", type=int, default=None, help="并行进程数（None = 自动）")
    parser.add_argument("--max-ticks", type=int)
    parser.add_argument("--n-h", type=int, default=None,
                        help="覆盖人类 agent 数量（论文用 1000；快速演示可用更小值）")
    parser.add_argument("--msg-budget", type=int, default=0,
                        help="传播副本数达到该值即中止运行（0 表示不限制）")
    add_network_options(parser)
    parser.set_defaults(network_p=None, topology=None, ws_k=None, placement=None)
    parser.add_argument("--output-dir", type=Path, help="指定输出目录，默认按批次创建新目录")
    args = parser.parse_args()

    for key in ("reps", "processes", "max_ticks", "n_h"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error(f"{key} 必须为正整数")
    if args.msg_budget < 0:
        parser.error("消息预算必须非负")
    output_dir = args.output_dir
    if output_dir is None:
        root = OUT_DIR / "runs"
        root.mkdir(parents=True, exist_ok=True)
        output_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=root))
    print(f"批次目录：{output_dir.resolve()}", flush=True)
    paths = []
    names = EXPERIMENTS if args.experiment == "all" else [args.experiment]
    for name in names:
        paths.append(run_experiment(name, reps=args.reps, processes=args.processes,
                                    max_ticks=args.max_ticks, n_h=args.n_h, msg_budget=args.msg_budget,
                                    placement=args.placement, output_dir=output_dir, topology=args.topology,
                                    network_p=args.network_p, ws_k=args.ws_k))
    summary = "实验总结.md" if args.experiment == "all" else f"{paths[0].stem}_总结.md"
    write_summary(paths, output_dir / summary)


if __name__ == "__main__":
    main()
