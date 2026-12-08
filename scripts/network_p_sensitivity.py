"""Network sensitivity of BotSim experiments 2 and 3 (same random placements and seeds)."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

import networkx as nx
import pandas as pd

from botsim.params import EXPERIMENT_NAMES
from scripts.native_formal import DEFAULT_KERNEL_DIR, run
from scripts.run_experiments import build_run_specs

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "outputs/runs/20261208_ic_correction/random"
OUT = BASELINE / "diagnostics/network_p"
CHECKS = {(2, .1), (2, 1.5), (3, 1.6)}


def network_spec(case, spec, arm):
    n = spec["n_h"] + round(spec["n_h"]*spec["alpha1"])
    n += round(round(spec["n_h"]*spec["alpha1"])*spec[f"alpha{case}"])
    spec = dict(spec, placement="random")
    if arm == "er_dense":
        spec.update(topology="er", network_p=.05, topology_kwargs={})
    elif arm == "er_sparse":
        spec.update(topology="er", network_p=4/(n-1), topology_kwargs={})
    elif arm == "ws_dense":
        spec.update(topology="ws", network_p=.05, topology_kwargs={"k":2*round((n-1)*.05/2)})
    elif arm != "ws_sparse":
        raise ValueError(arm)
    return spec


def simulate(job):
    case, arm, spec = job
    row, trace = run(spec, DEFAULT_KERNEL_DIR/"native_parallel_opt.dll", 2)
    row.update(experiment=case, arm=arm, observed_horizon=spec["max_ticks"],
               bad_at_tick3=int(trace[2]) if len(trace)>=3 else None)
    return row


def morphology(job):
    from botsim.model import BotSimModel, BAD_BOT, HUMAN
    case, arm, spec = job
    m = BotSimModel(**spec)
    humans = {a.pos for a in m.agents if a.kind == HUMAN}
    bad = {a.pos for a in m.agents if a.kind == BAD_BOT}
    traversable = m.G.subgraph(humans | bad)
    unreachable = sum(len(cc) for cc in nx.connected_components(traversable) if cc.isdisjoint(bad))
    return dict(experiment=case, arm=arm, ratio=spec[f"alpha{case}"], seed=spec["seed"],
                nodes=len(m.G), edges=m.G.number_of_edges(), mean_degree=2*m.G.number_of_edges()/len(m.G),
                clustering=nx.average_clustering(m.G), unreachable_humans=unreachable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    formal, dense_jobs, controls, struct = [], [], [], []
    for case in (2,3):
        name = EXPERIMENT_NAMES[case-1]
        old = pd.read_csv(BASELINE/f"{name}.csv")
        assert old.placement.eq("random").all() and old.n_h.eq(1000).all() and old.max_ticks.eq(100).all()
        formal.append(old.assign(experiment=case,arm="ws_sparse",observed_horizon=100))
        for spec in build_run_specs(name):
            dense_jobs.append((case,"er_dense",network_spec(case,spec,"er_dense")))
            if (case,spec[f"alpha{case}"]) in CHECKS:
                for arm in ("er_dense","er_sparse","ws_dense","ws_sparse"):
                    choice = network_spec(case,spec,arm)
                    struct.append((case,arm,choice))
                    if arm in ("er_sparse","ws_dense"):
                        controls.append((case,arm,dict(choice,max_ticks=8)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        dense=pd.DataFrame(pool.map(simulate,dense_jobs,chunksize=3))
        dose_order = ["experiment", "arm", "alpha1", "alpha2", "alpha3", "seed"]
        dense.sort_values(dose_order, inplace=True)
        dense.to_csv(OUT/"er_runs.csv",index=False)
        print(f"Dense ER: {dense.all_bad_tick.count()}/{len(dense)} reached all bad within 100 ticks",flush=True)
        control=pd.DataFrame(pool.map(simulate,controls,chunksize=2))
        control.sort_values(dose_order, inplace=True)
        control.to_csv(OUT/"matched_controls_first8.csv",index=False)
        graph=pd.DataFrame(pool.map(morphology,struct,chunksize=3))
        graph.sort_values(["experiment", "arm", "ratio", "seed"], inplace=True)
        graph.to_csv(OUT/"graph_metrics.csv",index=False)
    both=pd.concat([*formal,dense],ignore_index=True)
    both["ratio"]=both["alpha2"].where(both.experiment.eq(2),both["alpha3"])
    both.groupby(["experiment","arm","ratio"]).agg(
        runs=("seed","size"),majority_events=("bad_human_majority_tick","count"),
        majority_mean=("bad_human_majority_tick","mean"),all_events=("all_bad_tick","count"),
        all_mean=("all_bad_tick","mean")).to_csv(OUT/"by_dose.csv")
    print(OUT,flush=True)


if __name__=="__main__":
    main()
