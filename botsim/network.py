"""BotSim 的网络拓扑工厂。

构建 agent 之间的静态网络。默认配置复现论文关键参数表中的设定：
“起始网络中任意两个 agent 之间形成连边的概率”p=0.05，实现为
Erdos-Renyi 随机图。

可通过 ``topology`` 参数选择其它拓扑（Watts-Strogatz 小世界、
Barabasi-Albert 无标度）；新拓扑可注册到 ``TOPOLOGIES`` 中。
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import networkx as nx


def er_graph(n: int, p: float, seed: int | None = None) -> nx.Graph:
    """Erdos-Renyi 随机图：``n`` 个节点中任意一对节点以概率 ``p`` 连边。"""
    return nx.erdos_renyi_graph(n=n, p=p, seed=seed)


def ws_graph(n: int, p: float, k: int = 4, seed: int | None = None) -> nx.Graph:
    """Watts-Strogatz 小世界图：``k`` 个最近邻构成的环，以概率 ``p`` 重连。"""
    if k >= n:
        raise ValueError(f"Watts-Strogatz 图要求 k={k} 小于 n={n}")
    return nx.watts_strogatz_graph(n=n, k=k, p=p, seed=seed)


def ba_graph(n: int, p: float, m: int = 2, seed: int | None = None) -> nx.Graph:
    """Barabasi-Albert 优先连接图（``p`` 仅为统一接口保留，实际未使用）。"""
    if m >= n:
        raise ValueError(f"Barabasi-Albert 图要求 m={m} 小于 n={n}")
    return nx.barabasi_albert_graph(n=n, m=m, seed=seed)


TOPOLOGIES: dict[str, Callable[..., nx.Graph]] = {
    "er": er_graph,
    "ws": ws_graph,
    "ba": ba_graph,
}


def build_network(
    n_nodes: int,
    topology: str = "er",
    p: float = 0.05,
    seed: int | None = None,
    **kwargs: Any,
) -> nx.Graph:
    """使用指定的拓扑，构建包含 ``n_nodes`` 个节点的无向图。"""
    if topology not in TOPOLOGIES:
        raise ValueError(
            f"未知的拓扑 {topology!r}；可选：{sorted(TOPOLOGIES)}"
        )
    return TOPOLOGIES[topology](n=n_nodes, p=p, seed=seed, **kwargs)