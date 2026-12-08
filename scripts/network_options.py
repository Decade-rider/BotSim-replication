"""Shared network options for single runs and batch experiments."""
from argparse import ArgumentParser

from botsim.params import DEFAULT_PARAMS


def add_network_options(parser: ArgumentParser) -> None:
    parser.add_argument("--network-p", type=float, default=DEFAULT_PARAMS["network_p"])
    parser.add_argument("--topology", choices=["er", "ws", "ba"], default=DEFAULT_PARAMS["topology"])
    parser.add_argument("--ws-k", type=int, default=DEFAULT_PARAMS["topology_kwargs"]["k"],
                        help="Watts-Strogatz 初始近邻数")
    parser.add_argument("--placement", choices=["clustered", "random"], default="clustered")
