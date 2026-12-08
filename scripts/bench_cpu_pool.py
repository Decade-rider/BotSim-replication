"""Compare process versus thread dispatch on identical experiment-4 prefixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter, time_ns

from scripts.native_formal import DEFAULT_KERNEL_DIR, run
from scripts.run_experiments import build_run_specs


def measure_one(args):
    spec, dll, threads = args
    return run(spec, dll, threads)[1].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--kernel-dir", type=Path, default=DEFAULT_KERNEL_DIR)
    args = ap.parse_args()
    dll = args.kernel_dir.resolve() / "native_parallel_opt.dll"
    if not dll.is_file():
        raise FileNotFoundError(dll)
    provenance = args.folder.resolve() / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    evidence_path = provenance / f"cpu_layout_benchmark_{time_ns()}.json"
    base = build_run_specs("exp4_sweep_bad_ic", 1)[0]
    specs = [dict(base, alpha1=.8, alpha2=.6, max_ticks=32, seed=i*1000+1) for i in range(1,25)]
    evidence, expected = [], None
    for pool_type, networks, threads in [
        (ThreadPoolExecutor,6,4), (ProcessPoolExecutor,6,4), (ProcessPoolExecutor,8,3),
        (ProcessPoolExecutor,6,4), (ThreadPoolExecutor,6,4)
    ]:
        with pool_type(max_workers=networks) as pool:
            warmup = dict(specs[0], n_h=20, max_ticks=1)
            list(pool.map(measure_one, [(warmup, dll, threads)] * networks))
            start = perf_counter()
            traces = list(pool.map(measure_one, [(s,dll,threads) for s in specs]))
            seconds = perf_counter()-start
        if expected is not None and expected != traces:
            raise ValueError("Trace mismatch between CPU layouts")
        expected = traces
        evidence.append(dict(pool=pool_type.__name__, networks=networks, threads_each=threads,
                             elapsed=seconds))
        print(evidence[-1], flush=True)
        evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")


if __name__=="__main__":
    main()
