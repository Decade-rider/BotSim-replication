"""Run formal Experiments 1–3 and draw Figure 3 for one placement."""
import argparse
from contextlib import ExitStack
import json
import msvcrt
from pathlib import Path
from time import time

from botsim.params import EXPERIMENT_NAMES
from scripts.native_formal import DEFAULT_KERNEL_DIR
from scripts.resume_formal import Experiment, read_rows, schedule

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "runs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placement", choices=("clustered", "random"), default="random")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reuse-unaffected", type=Path, help="Batch with matching placement and completed experiments 1 and 3")
    parser.add_argument("--kernel-dir", type=Path, default=DEFAULT_KERNEL_DIR)
    args = parser.parse_args()
    folder = (args.output_dir or RUNS / "20261208_ic_correction" / args.placement).resolve()
    kernel_dir = args.kernel_dir.resolve()
    for dll in ("native_ticks.dll", "native_parallel_opt.dll"):
        if not (kernel_dir / dll).is_file():
            raise FileNotFoundError(kernel_dir / dll)
    folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((folder / "writer.lock").open("a+b"))
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if args.reuse_unaffected:
            from scripts.run_experiments import build_run_specs, run_key, write_sorted_runs
            for name in (EXPERIMENT_NAMES[0], EXPERIMENT_NAMES[2]):
                target = folder / f"{name}.csv"
                if target.exists() or target.with_suffix(".partial.csv").exists():
                    continue
                source = args.reuse_unaffected / target.name
                specs = {run_key(s): dict(s, placement=args.placement) for s in build_run_specs(name)}
                if read_rows(source, specs).keys() != specs.keys():
                    raise ValueError(f"Incomplete source batch: {source}")
                write_sorted_runs(source, target)
        exps = [Experiment(folder, name, stack, placement=args.placement) for name in EXPERIMENT_NAMES[:3]]
        schedule(folder, exps, 24, 1.75, "native_parallel_opt.dll", True, kernel_dir=kernel_dir)

        import matplotlib.pyplot as plt
        import pandas as pd
        from scripts.paper_figures import ALL_BAD, MAJORITY, figure3

        frames = []
        for exp in exps:
            rows = read_rows(exp.path, exp.specs)
            if rows.keys() != exp.specs.keys():
                raise ValueError(f"Incomplete experiment: {exp.name}")
            frames.append(pd.read_csv(exp.path))
        out = folder / "paper_figures"
        out.mkdir(exist_ok=True)
        with plt.rc_context({"pdf.fonttype": 42, "font.size": 10, "axes.titlesize": 11}):
            figure3(frames, out)
        summary = []
        for exp, frame in zip(exps, frames):
            row = {"experiment": exp.name, "runs": len(frame)}
            for metric in (MAJORITY, ALL_BAD):
                row[metric + "_events"] = frame[metric].count()
                row[metric + "_mean"] = frame[metric].mean()
            summary.append(row)
        pd.DataFrame(summary).to_csv(folder / "summary.csv", index=False)
        progress = folder / "progress.json"
        status = json.loads(progress.read_text()) if progress.exists() else {}
        status.update(finished=True, time=time(), placement=args.placement, active_runs=0,
                      active_cpu_slots=0, completed={e.name: len(e.rows) for e in exps})
        tmp = progress.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
        tmp.replace(progress)
        print(f"Formal {args.placement} Figure 3: {out}", flush=True)


if __name__ == "__main__":
    main()
