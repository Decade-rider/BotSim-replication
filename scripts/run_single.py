"""运行单次 BotSim 模拟并打印结果摘要。

示例：
    uv run python scripts/run_single.py --alpha1 0.2 --seed 42 --verbose
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 确保中文输出使用 UTF-8 编码（兼容 Windows 控制台与管道捕获）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import argparse

from scripts.network_options import add_network_options
from botsim.model import FLIP_OPPOSITE, PROPAGATE_FULL, BotSimModel


def main() -> None:
    parser = argparse.ArgumentParser(description="运行单次 BotSim 模拟。")
    parser.add_argument("--n-h", type=int, default=1000, help="人类 agent 数量")
    parser.add_argument("--alpha1", type=float, default=0.2, help="坏机器人 / 人类")
    parser.add_argument("--alpha2", type=float, default=0.0, help="纠错机器人 / 坏机器人")
    parser.add_argument("--alpha3", type=float, default=0.0, help="好机器人 / 坏机器人")
    parser.add_argument("--p-g", type=float, default=0.4)
    parser.add_argument("--p-c", type=float, default=0.8)
    parser.add_argument("--p-p", type=float, default=0.8)
    parser.add_argument("--threshold", type=int, default=72)
    parser.add_argument("--max-ticks", type=int, default=100)
    parser.add_argument("--propagate-mode", default=PROPAGATE_FULL, choices=["full", "generated_only"])
    parser.add_argument("--flip-rule", default=FLIP_OPPOSITE, choices=["opposite", "net"])
    parser.add_argument("--no-reset", action="store_true", help="翻转时不要重置曝光计数")
    parser.add_argument("--oneway", action="store_true", help="只允许好 → 坏的翻转")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--verbose", action="store_true", help="打印每个 tick 的人类数量")
    add_network_options(parser)
    args = parser.parse_args()

    topology_kwargs = {"k": args.ws_k} if args.topology == "ws" else {}
    model = BotSimModel(
        placement=args.placement,
        n_h=args.n_h,
        alpha1=args.alpha1,
        alpha2=args.alpha2,
        alpha3=args.alpha3,
        p_g=args.p_g,
        p_c=args.p_c,
        p_p=args.p_p,
        threshold=args.threshold,
        network_p=args.network_p,
        topology=args.topology,
        topology_kwargs=topology_kwargs,
        max_ticks=args.max_ticks,
        propagate_mode=args.propagate_mode,
        flip_rule=args.flip_rule,
        flip_resets_counts=not args.no_reset,
        flip_oneway=args.oneway,
        seed=args.seed,
    )

    model.run()

    print("=" * 60)
    print("BotSim 单次运行摘要")
    print("=" * 60)
    for k, v in model.summary().items():
        print(f"  {k}: {v}")

    if args.verbose:
        df = model.datacollector.get_model_vars_dataframe()
        print("\n每个 tick 的好/坏人类数量：")
        print(df.to_string())


if __name__ == "__main__":
    main()