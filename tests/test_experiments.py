from collections import Counter

import pytest

from botsim.params import EXPERIMENTS, EXPECTED_RUNS
from scripts.run_experiments import _run_single, build_run_specs


def test_publish_runs_preserves_checkpoint_and_orders_numeric_keys(tmp_path):
    from scripts.run_experiments import write_sorted_runs
    partial = tmp_path / "runs.partial.csv"
    final = tmp_path / "runs.csv"
    header = "alpha1,alpha2,alpha3,seed,all_bad_tick"
    rows = ["0.2,0.3,0,1001,", "0.2,0.2,0,10001,18", "0.2,0.2,0,2001,"]
    partial.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    original = partial.read_bytes()
    write_sorted_runs(partial, final)
    assert final.read_text(encoding="utf-8").splitlines() == [header, rows[2], rows[1], rows[0]]
    assert partial.read_bytes() == original


def test_formal_cli_execution_defaults_and_overrides():
    pytest.importorskip("msvcrt")  # The native formal runner uses Windows DLLs.
    from scripts.resume_formal import parse_args

    defaults = parse_args(["batch"])
    assert defaults.parallel_kernel == "native_parallel_opt.dll"
    assert defaults.process_pool is True
    assert parse_args(["batch", "--process-pool"]).process_pool is True

    legacy = parse_args(["batch", "--parallel-kernel", "native_parallel.dll", "--no-process-pool"])
    assert legacy.parallel_kernel == "native_parallel.dll"
    assert legacy.process_pool is False


def test_formal_grid_and_seed_schedule():
    for name, expected in zip(EXPERIMENTS, (150, 225, 300, 1500, 3000), strict=True):
        specs = build_run_specs(name)
        assert len(specs) == EXPECTED_RUNS[name] == expected
        groups = Counter((s["alpha1"], s["alpha2"], s["alpha3"]) for s in specs)
        assert set(groups.values()) == {15}
        assert len({(s["alpha1"], s["alpha2"], s["alpha3"], s["seed"]) for s in specs}) == expected
        assert all(s["n_h"] == 1000 and s["max_ticks"] == 100 for s in specs)
    grid = EXPERIMENTS["exp5_sweep_bad_good"]
    assert grid["alpha1"] == [i / 10 for i in range(1, 21)]
    assert grid["alpha3"] == [i / 10 for i in range(1, 11)]


def test_budget_stop_is_distinct_from_tick_limit():
    spec = build_run_specs("exp1_vary_bad_bots", reps=1)[0]
    spec.update(n_h=20, p_g=1, p_p=1, max_ticks=3)
    limited = _run_single(dict(spec, msg_budget=1))
    full = _run_single(spec)
    assert (limited["stop_reason"], limited["Step"]) == ("message_budget", 1)
    assert (full["stop_reason"], full["Step"]) == ("max_ticks", 3)
