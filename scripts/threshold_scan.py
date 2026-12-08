"""Threshold sensitivity experiment for Figure 5 (separate from Experiments 1–5)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from botsim.model import BotSimModel
from botsim.params import DEFAULT_PARAMS

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = range(10, 101, 10)
SEEDS = [1000 * i + 1 for i in range(1, 16)]
MAJORITY = "bad_human_majority_tick"


def first_majority(spec):
    model = BotSimModel(**spec)
    while model.running and model.bad_human_majority_tick is None:
        model.step()
    return {"threshold": spec["threshold"], "seed": spec["seed"],
            MAJORITY: model.bad_human_majority_tick, "last_tick": model.steps}


def scan(processes=None):
    params = dict(DEFAULT_PARAMS, n_h=1000, alpha1=0.2, alpha2=0.0, alpha3=0.0,
                  placement="clustered", max_ticks=100)
    specs = [dict(params, threshold=t, seed=s) for t in THRESHOLDS for s in SEEDS]
    signature = hashlib.sha256(json.dumps(specs, sort_keys=True).encode())
    for source in ("botsim/model.py", "botsim/network.py", "scripts/threshold_scan.py", "uv.lock"):
        signature.update((ROOT / source).read_bytes())
    folder = ROOT / "outputs" / "threshold_scan"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"figure5_{signature.hexdigest()[:16]}.csv"
    if path.is_file():
        return path
    print("Figure 5: running 10 thresholds x 15 seeds with 1,000 humans.", flush=True)
    with NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False, mode="w",
                            newline="", encoding="utf-8") as tmp:
        partial = Path(tmp.name)
        try:
            writer = csv.DictWriter(tmp, fieldnames=["threshold", "seed", MAJORITY, "last_tick"])
            writer.writeheader()
            with ProcessPoolExecutor(max_workers=processes or min(6, os.cpu_count() or 1)) as pool:
                for i, row in enumerate(pool.map(first_majority, specs), 1):
                    writer.writerow(row)
                    if i % len(SEEDS) == 0:
                        print(f"Figure 5: {i}/{len(specs)}", flush=True)
        except BaseException:
            tmp.close()
            partial.unlink(missing_ok=True)
            raise
    partial.replace(path)
    return path
