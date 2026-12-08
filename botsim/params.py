"""Mesa 模型默认值及论文实验的 TOML 配置。"""
from __future__ import annotations

import tomllib
from decimal import Decimal
from math import prod
from pathlib import Path

# --------------------------------------------------------------------------- #
# 默认参数（论文“关键参数”表）
# --------------------------------------------------------------------------- #
DEFAULT_PARAMS = {
    "n_h": 1000,
    "alpha1": 0.2,
    "alpha2": 0.0,
    "alpha3": 0.0,
    "p_g": 0.4,
    "p_c": 0.8,
    "p_p": 0.8,
    "threshold": 72,
    "network_p": 0.05,
    "topology": "ws",
    "topology_kwargs": {"k": 4},
    "max_ticks": 100,
    "propagate_mode": "full",
    "flip_rule": "opposite",
    "flip_resets_counts": True,
}

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
EXPERIMENT_NAMES = (
    "exp1_vary_bad_bots", "exp2_vary_ic_bots", "exp3_vary_good_bots",
    "exp4_sweep_bad_ic", "exp5_sweep_bad_good",
)
REPS = 15  # 论文正式实验的重复次数


def _ratio_values(value):
    if isinstance(value, (float, int)):
        if value < 0:
            raise ValueError("机器人比例必须非负")
        return value
    start, stop, step = (Decimal(str(value[key])) for key in ("start", "stop", "step"))
    if start < 0 or step <= 0 or stop < start or (stop - start) % step:
        raise ValueError(f"比例网格无法按指定步长包含两个端点: {value}")
    return [float(start + step * i) for i in range(int((stop - start) / step) + 1)]


def load_config(path: Path) -> tuple[dict, int]:
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    params, reps = config["model"], config["repetitions"]
    if type(reps) is not int or reps < 1:
        raise ValueError(f"{path}: repetitions 必须是正整数")
    for name in ("alpha1", "alpha2", "alpha3"):
        params[name] = _ratio_values(params[name])
    if params["n_h"] < 1 or params["max_ticks"] < 1 or params["threshold"] < 1:
        raise ValueError(f"{path}: 人类数、步数和阈值必须为正")
    if any(not 0 <= params[name] <= 1 for name in ("network_p", "p_g", "p_c", "p_p")):
        raise ValueError(f"{path}: 概率必须介于 0 和 1 之间")
    return params, reps


EXPERIMENTS = {}
REPETITIONS = {}
for name in EXPERIMENT_NAMES:
    EXPERIMENTS[name], REPETITIONS[name] = load_config(CONFIG_DIR / f"{name}.toml")

EXPECTED_RUNS = {
    name: REPETITIONS[name] * prod(len(v) for v in params.values() if isinstance(v, list))
    for name, params in EXPERIMENTS.items()
}

