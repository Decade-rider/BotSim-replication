"""Checkpointed formal run using Mesa initialization and CPU-only native ticks.

The default DLL directory is build/native. To resume experiments 1–4:
    uv run python -m scripts.resume_formal outputs/runs/correction_only_formal --through 4
"""
import argparse
import csv
import ctypes as ct
from ctypes import wintypes
import json
import math
import msvcrt
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter, process_time, sleep, time

from botsim.params import EXPERIMENT_NAMES
from scripts.native_formal import DEFAULT_KERNEL_DIR, run
from scripts.run_experiments import RESULT_COLUMNS, build_run_specs, run_key, write_sorted_runs, write_summary

GIB = 1024**3


class MemoryStatus(ct.Structure):
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
        (s, ct.c_uint64) for s in ("total", "available", "commit", "commit_free",
                                    "virtual", "virtual_free", "extended")]


class ProcessMemory(ct.Structure):
    _fields_ = [("length", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (s, ct.c_size_t) for s in ("peak_ws", "ws", "peak_paged", "paged",
                                    "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]


def memory():
    status = MemoryStatus()
    status.length = ct.sizeof(status)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)):
        raise OSError("GlobalMemoryStatusEx")
    proc = ProcessMemory()
    proc.length = ct.sizeof(proc)
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(proc), proc.length):
        raise OSError("GetProcessMemoryInfo")
    return status.available / GIB, status.commit_free / GIB, proc.ws / GIB


def identity(spec):
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def read_rows(path, specs):
    if not path.exists() or not path.stat().st_size:
        return {}
    rows = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = run_key(row)
            if key not in specs or key in rows:
                raise ValueError(f"Unexpected or duplicate row in {path}: {key}")
            spec = specs[key]
            if spec["alpha2"] > 0 and row.get("ic_generates_originals") != "False":
                raise ValueError(f"{path}: correction bots used an older generation rule; use a new batch directory")
            for field in ("n_h", "max_ticks", "threshold", "network_p", "p_g", "p_c", "p_p"):
                if float(row[field]) != spec[field]:
                    raise ValueError(f"{path}: {field} differs from formal configuration")
            for field in ("placement", "topology", "flip_rule", "propagate_mode", "flip_resets_counts", "flip_oneway"):
                if row[field] != str(spec[field]):
                    raise ValueError(f"{path}: {field} differs from formal configuration")
            reached = bool(row["all_bad_tick"])
            if (int(row["ws_k"]) != spec["topology_kwargs"]["k"] or row["msg_budget"]
                    or row["stop_reason"] != ("all_bad" if reached else "max_ticks")
                    or int(row["Step"]) != (int(row["all_bad_tick"]) if reached else spec["max_ticks"])
                    or int(row["n_bad_humans"]) + int(row["n_good_humans"]) != spec["n_h"]
                    or (int(row["n_bad_humans"]) == spec["n_h"]) != reached):
                raise ValueError(f"Invalid final state in {path}: {key}")
            rows[key] = row
    return rows


class Experiment:
    def __init__(self, folder, name, stack, *, placement=None):
        self.name = name
        self.path = folder / f"{name}.csv"
        self.partial = self.path.with_suffix(".partial.csv")
        self.specs = {run_key(s): s for s in build_run_specs(name)}
        if placement is not None:
            for spec in self.specs.values():
                spec["placement"] = placement
        complete = self.path.is_file()
        self.rows = read_rows(self.path if complete else self.partial, self.specs)
        self.stream = None
        if complete:
            if self.specs.keys() != self.rows.keys():
                raise ValueError(f"Incomplete final CSV: {self.path}")
        else:
            header = not self.partial.exists() or self.partial.stat().st_size == 0
            if not header:
                with self.partial.open(encoding="utf-8", newline="") as f:
                    if next(csv.reader(f)) != RESULT_COLUMNS:
                        raise ValueError(f"{self.partial}: old checkpoint format; use a new batch directory")
            self.stream = stack.enter_context(self.partial.open("a", newline="", encoding="utf-8"))
            self.writer = csv.DictWriter(self.stream, fieldnames=RESULT_COLUMNS)
            if header:
                self.writer.writeheader()
                self.stream.flush()
            self.finalize_if_done()

    def finalize_if_done(self):
        if self.stream is not None and len(self.rows) == len(self.specs):
            self.stream.close()
            write_sorted_runs(self.partial, self.path)
            self.partial.unlink()
            self.stream = None
            print(f"completed {self.name}: {len(self.rows)}", flush=True)

    def store(self, row):
        self.writer.writerow(row)
        self.stream.flush()
        self.rows[run_key(row)] = row
        self.finalize_if_done()


def estimated_gib(spec):
    n = spec["n_h"] * (1 + spec["alpha1"]*(1 + spec["alpha2"] + spec["alpha3"]))
    return .15 + .53 * (n/1000)**2


def timed_run(spec, dll, team, isolated):
    start, cpu_start = perf_counter(), process_time()
    row, _ = run(spec, dll, team)
    return row, perf_counter()-start, process_time()-cpu_start if isolated else None


def schedule(folder, experiments, threads, reserve, parallel_kernel, use_process_pool, *, kernel_dir=None):
    kernel_dir = DEFAULT_KERNEL_DIR if kernel_dir is None else Path(kernel_dir).resolve()
    verified = {}
    for exp in experiments:
        for k, row in exp.rows.items():
            verified[identity(exp.specs[k])] = row
    queue = {}
    for exp in experiments:
        for k, spec in exp.specs.items():
            if k in exp.rows:
                continue
            key = identity(spec)
            if key in verified:
                exp.store(verified[key])
            else:
                if key not in queue:
                    queue[key] = (spec, [], estimated_gib(spec))
                queue[key][1].append(exp)
    active = {}
    initial_free, _, base_ws = memory()
    last_update = 0
    # On Windows a process pool keeps each native OpenMP team in its own
    # process. Bound the number of interpreters as well as native CPU slots.
    estimated_jobs = max(1, int((memory()[0]-reserve) / min(
        (v[2] for v in queue.values()), default=1)))
    workers = min(threads, estimated_jobs) if use_process_pool else threads
    executor = ProcessPoolExecutor if use_process_pool else ThreadPoolExecutor
    provenance = folder / "provenance"
    provenance.mkdir(exist_ok=True)
    timings_path = provenance / "formal_cpu_timings.csv"
    needs_header = not timings_path.exists() or not timings_path.stat().st_size
    with executor(max_workers=workers) as pool, timings_path.open("a", newline="", encoding="utf-8") as timing_file:
        timings = csv.writer(timing_file)
        if needs_header:
            timings.writerow(["experiment","alpha1","alpha2","alpha3","seed","cpu_slots",
                             "kernel","pool","started_unix","finished_unix","wall_seconds",
                             "worker_wall_seconds","worker_cpu_seconds","ticks"])
        while queue or active:
            free, commit_free, working = memory()
            busy_cpu = sum(job[2] for job in active.values())
            reserved = sum(job[1] for job in active.values())
            # Reserve for the late, message-heavy ticks of all in-flight runs.
            budget = min(free + max(0, working-base_ws), commit_free + reserved) - reserve
            if use_process_pool:
                # Child heaps do not appear in the coordinator's working set.
                budget = min(initial_free-.15*workers, free+reserved,
                             commit_free+reserved) - reserve
            if queue and len(active)<workers and busy_cpu < threads and free > reserve:
                candidate = next((k for k,v in queue.items() if v[2] <= budget-reserved), None)
                if candidate is not None or (not active and commit_free > reserve + next(iter(queue.values()))[2]):
                    if candidate is None:
                        candidate = next(iter(queue))
                    spec, destinations, cost = queue.pop(candidate)
                    copies = min(workers-len(active), max(1, int((budget-reserved)/cost)))
                    slots = min(threads-busy_cpu, max(1, math.ceil((threads-busy_cpu)/copies)))
                    if slots == 2 and copies >= 6:
                        slots = 1  # original single-thread kernel wins per CPU on small graphs
                    dll = "native_ticks.dll" if slots == 1 else parallel_kernel
                    started = time()
                    future = pool.submit(timed_run, spec, kernel_dir/dll, None if slots==1 else slots,
                                         use_process_pool)
                    active[future] = (destinations, cost, slots, started, dll)
                    continue
            if time() - last_update >= 30:
                status = dict(pid=os.getpid(), time=time(), active_runs=len(active), active_cpu_slots=busy_cpu,
                              cpu_budget=threads, reserve_gib=reserve, available_gib=round(free,2),
                              working_set_gib=round(working,2),
                              working_set_scope="coordinator" if use_process_pool else "all active threads",
                              executor=executor.__name__, parallel_kernel=parallel_kernel,
                              completed={e.name:len(e.rows) for e in experiments})
                tmp = folder/"progress.tmp"
                tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
                tmp.replace(folder/"progress.json")
                last_update = time()
            if not active:
                sleep(2)
                continue
            done, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
            for fut in done:
                targets, _, slots, started, dll = active.pop(fut)
                row, worker_wall, cpu_seconds = fut.result()
                for target in targets:
                    target.store(row)
                finished = time()
                timings.writerow([targets[0].name, row["alpha1"], row["alpha2"], row["alpha3"],
                                 row["seed"], slots, dll, executor.__name__, started, finished,
                                 round(finished-started,3), round(worker_wall,3),
                                 round(cpu_seconds,3) if cpu_seconds is not None else "", row["Step"]])
                timing_file.flush()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--kernel-dir", type=Path, default=DEFAULT_KERNEL_DIR,
                    help="Compiled DLL directory (default: build/native)")
    ap.add_argument("--cpu-threads","--workers",type=int,default=os.cpu_count() or 1)
    ap.add_argument("--reserve-gib", type=float, default=1.75)
    ap.add_argument("--parallel-kernel", choices=("native_parallel.dll","native_parallel_opt.dll"),
                    default="native_parallel_opt.dll", help="Parallel CPU kernel (default: %(default)s)")
    ap.add_argument("--process-pool", action=argparse.BooleanOptionalAction, default=True,
                    help="Use a process pool (default); --no-process-pool selects a thread pool")
    ap.add_argument("--through", type=int, choices=(4,5), default=5,
                    help="Run experiments 1–4 or 1–5 and analyze only that scope")
    args = ap.parse_args(argv)
    if args.cpu_threads < 1 or args.reserve_gib < 0:
        ap.error("Invalid CPU/RAM settings")
    return args


def main():
    import subprocess
    import sys
    args = parse_args()
    folder = args.folder.resolve()
    kernel_dir = args.kernel_dir.resolve()
    for filename in ("native_ticks.dll", args.parallel_kernel):
        if not (kernel_dir/filename).is_file():
            raise FileNotFoundError(kernel_dir/filename)
    folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((folder/"writer.lock").open("a+b"))
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        exps = [Experiment(folder, name, stack) for name in EXPERIMENT_NAMES[:args.through]]
        schedule(folder, exps, args.cpu_threads, args.reserve_gib, args.parallel_kernel,
                 args.process_pool, kernel_dir=kernel_dir)
        scope = folder if args.through == 5 else folder/"experiments_1_to_4"
        scope.mkdir(exist_ok=True)
        summary = folder/"实验总结.md" if args.through == 5 else folder/"实验1至4总结.md"
        write_summary([e.path for e in exps], summary)
        from scripts.paper_statistics import load_formal, compute
        frames=load_formal(folder, through=args.through)
        compute(frames, scope/"statistics")
        if args.through==5:
            subprocess.run([sys.executable, "-m", "scripts.paper_figures", "--run-dir", str(folder)],check=True)
        else:
            import matplotlib.pyplot as plt
            from scripts.paper_figures import figure3, figure4, figure5
            from scripts.threshold_scan import scan
            figures=scope/"paper_figures"
            figures.mkdir(exist_ok=True)
            tables=[group for _,group in frames.groupby("experiment",sort=True)]
            with plt.rc_context({"pdf.fonttype":42,"font.size":10,"axes.titlesize":11}):
                figure3(tables,figures)
                figure4(tables,figures)
                figure5(figures,scan())
        progress=folder/"progress.json"
        status=json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else {}
        status.update(time=time(),active_runs=0,active_cpu_slots=0,
                      completed={e.name:len(e.rows) for e in exps},finished=True)
        tmp=folder/"progress.tmp"
        tmp.write_text(json.dumps(status,indent=2),encoding="utf-8")
        tmp.replace(progress)
        print("Completed formal statistics and figures",flush=True)


if __name__=="__main__":
    main()
