"""BotSim 模型：论文《Ng & Carley (2026), JASSS 29(1):4》的 Mesa 3.x 复现。

模型按照论文描述，每个 tick 依次执行四个阶段：
  1. 信息生成（Information Generation）
  2. 信息消费（Information Consumption）
  3. 信息传播（Information Propagation）
  4. 状态更新（Status Update）

消息流（假设，详见 README）：每个 agent 持有 ``inbox``（上一 tick 结束时
收到的信息）与 ``to_send``（本 tick 开始时自己生成的信息）。
消费阶段处理 inbox（人类累计曝光；机器人转换持有的信息）。
传播阶段转发消息（``full`` = inbox + 新生成，且对每条消息做去重以控制
消息量；“generated_only” = 只转发自己生成的消息），以概率 P_p 发送给
每个邻居。消息只在被接收/生成的当个 tick 内保留于 agent 队列中。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from mesa import Agent, Model
from mesa.datacollection import DataCollector
from mesa.space import NetworkGrid

from botsim.network import build_network
from botsim.params import DEFAULT_PARAMS

# --------------------------------------------------------------------------- #
# 信息（Info）
# --------------------------------------------------------------------------- #

GOOD = "good"
BAD = "bad"


@dataclass(frozen=True)
class Info:
    """agent 之间交换的单条信息。"""

    kind: str  # 信息类型：GOOD 或 BAD
    origin_id: int  # 生成该信息的 agent 的 unique_id
    tick: int  # 生成该信息时的模型 tick
    sequence: int = 0
    key: tuple[int, int, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "key", (self.origin_id, self.tick, self.sequence))


# --------------------------------------------------------------------------- #
# Agent 类型
# --------------------------------------------------------------------------- #

HUMAN = "human"
BAD_BOT = "bad_bot"
IC_BOT = "ic_bot"  # 纠错机器人（Info-Correction Bot）
GOOD_BOT = "good_bot"

#: 传播模式
PROPAGATE_FULL = "full"  # 转发收到的 + 新生成的消息（去重）
PROPAGATE_GENERATED = "generated_only"  # 只转发自己生成的消息

#: agent 的“已转发一次”去重集合中保留多少 tick 的消息；
#: 更早的条目会被剪枝，避免旧消息被重复传播（同时限制内存与消息量）。
SEEN_WINDOW = 15

#: 人类状态变化规则
FLIP_OPPOSITE = "opposite"  # 累计对立类型曝光达到 t 时翻转
FLIP_NET = "net"  # 某一类型的累计曝光领先另一类型 t 时翻转


class BotSimAgent(Agent):
    """BotSim 中的 agent：人类（Good/Bad 状态）或三类机器人之一。"""

    def __init__(self, model: Model, kind: str = HUMAN):
        super().__init__(model)
        self.kind = kind
        # 机器人是预编程的：坏机器人相信 Bad，有益机器人相信 Good。
        self.state = BAD if kind == BAD_BOT else GOOD
        self.good_consumed = 0  # 累计消费的好信息数（仅人类）
        self.bad_consumed = 0  # 累计消费的坏信息数（仅人类）
        self.inbox: list[Info] = []  # 上一 tick 结束时收到的信息
        self.to_send: list[Info] = []  # 本 tick 开始时生成的信息
        self._seen: set[tuple[int, int, int]] = set()  # 已转发一次的（来源、生成时刻、批内序号）
        self._neighbors: list[BotSimAgent] | None = None  # 缓存的邻居列表
        self._outbox: list[tuple[BotSimAgent, Info]] = []  # 计算好的待发送项（prepare 阶段）
        self._held: set[tuple[int, int, int]] = set()  # 本 tick 内 inbox 中的去重编码键
        self._held_tick: int = -1

    # ------------------------------------------------------------------ #
    # 辅助属性
    # ------------------------------------------------------------------ #
    @property
    def is_human(self) -> bool:
        return self.kind == HUMAN

    @property
    def is_bot(self) -> bool:
        return not self.is_human

    @property
    def is_bad(self) -> bool:
        return self.state == BAD

    # ------------------------------------------------------------------ #
    # 阶段 1：信息生成
    # ------------------------------------------------------------------ #
    def generate(self) -> None:
        """人类原创一条，坏机器人和好机器人原创两条，纠错机器人只处理来信。"""
        # 每个智能体仍抽取一次生成概率，与同种子的旧规则和消融实验配对。
        if self.model.rng.random() >= self.model.p_g or self.kind == IC_BOT:
            return
        batch_size = 1 if self.is_human else 2
        for sequence in range(batch_size):
            self.to_send.append(
                Info(kind=self.state, origin_id=self.unique_id, tick=self.model.steps, sequence=sequence)
            )

    # ------------------------------------------------------------------ #
    # 阶段 2：信息消费
    # ------------------------------------------------------------------ #
    def consume(self) -> None:
        """处理上一 tick 收到的信息。

        人类以概率 P_c 逐条累计曝光；机器人不消费，但会转换持有的信息：
        坏机器人把好信息转换为坏信息，纠错机器人把坏信息转换为好信息。
        """
        if self.is_human:
            for msg in self.inbox:
                if self.model.rng.random() < self.model.p_c:
                    if msg.kind == GOOD:
                        self.good_consumed += 1
                    else:
                        self.bad_consumed += 1
        else:
            converted: list[Info] = []
            for msg in self.inbox:
                if self.kind == BAD_BOT and msg.kind == GOOD:
                    converted.append(replace(msg, kind=BAD))
                elif self.kind == IC_BOT and msg.kind == BAD:
                    converted.append(replace(msg, kind=GOOD))
                else:
                    converted.append(msg)
            self.inbox = converted

    # ------------------------------------------------------------------ #
    # 阶段 3：信息传播
    # ------------------------------------------------------------------ #
    def allowed_kinds(self) -> frozenset[str]:
        """返回该 agent 会转发的信息类型集合。

        好人类同时传播好信息与坏信息；坏人类只传播坏信息；坏机器人只传播
        坏信息；纠错机器人与好机器人只传播好信息。
        """
        if self.is_human:
            return frozenset((GOOD, BAD)) if not self.is_bad else frozenset((BAD,))
        if self.kind == BAD_BOT:
            return frozenset((BAD,))
        return frozenset((GOOD,))  # IC_BOT, GOOD_BOT

    def prepare_propagate(self) -> None:
        """阶段 3a：决定转发哪些消息（只读自己的队列）。

        每条不同的消息（origin, tick, sequence）每个 agent 至多转发一次（``_seen``），
        从而限制消息量，同时让收到的消息仍能在网络中扩散
        （对应“筛选上一 tick 收到的消息”）。
        """
        model = self.model
        if model.propagate_mode == PROPAGATE_GENERATED:
            msgs = self.to_send
        else:  # PROPAGATE_FULL
            msgs = self.inbox + self.to_send
        allowed = self.allowed_kinds()
        if self._neighbors is None:
            self._neighbors = model.grid.get_neighbors(self.pos, include_center=False)
        neighbors = self._neighbors
        outbox = self._outbox
        outbox.clear()
        # 剪枝掉早于 SEEN_WINDOW 个 tick 的去重条目
        cutoff = model.steps - SEEN_WINDOW
        if cutoff > 0 and len(self._seen) > 2000:
            self._seen = {k for k in self._seen if k[1] >= cutoff}
        for msg in msgs:
            key = msg.key
            if key in self._seen:
                continue
            self._seen.add(key)
            if msg.kind not in allowed:
                continue
            for nb in neighbors:
                if model.rng.random() < model.p_p:
                    outbox.append((nb, msg))

    def deliver_propagate(self) -> None:
        """阶段 3b：把计算好的消息投递到邻居的 inbox。

        每条不同的消息每个邻居每 tick 至多投递一次（``_held``），
        因此人类的消费队列中每条信息只出现一次
        （曝光 = 收到的不重复信息条数）。
        """
        model = self.model
        outbox = self._outbox
        for nb, msg in outbox:
            if nb._held_tick != model.steps:
                nb._held = set()
                nb._held_tick = model.steps
            key = msg.key
            if key in nb._held:
                continue
            nb._held.add(key)
            nb.inbox.append(msg)
            model.total_propagated += 1
        self._outbox.clear()

    def clear_queues(self) -> None:
        """在 prepare 之后、deliver 之前清空上一 tick 的 inbox/to_send。

        这样本 tick 新投递的消息才能保留到下一 tick 的 inbox，
        使消息管线与 agent 执行顺序无关。
        """
        self.inbox = []
        self.to_send = []

    # ------------------------------------------------------------------ #
    # 阶段 4：状态更新
    # ------------------------------------------------------------------ #
    def update_state(self) -> None:
        """当消费量跨越阈值 t 时，人类翻转状态。

        ``flip_rule``：
          * "opposite" - 累计对立类型曝光达到 t 时翻转。
            当 ``flip_resets_counts=True``（默认）时，每次翻转都会重置计数，
            因此阈值是相对于当前状态的。
          * "net" - 某一类型累计曝光领先另一类型 t 时翻转（不重置）。
        """
        if not self.is_human:
            return
        if self.model.flip_rule == FLIP_NET:
            if self.state == GOOD and self.bad_consumed - self.good_consumed >= self.model.threshold:
                self.state = BAD
            elif (
                not self.model.flip_oneway
                and self.state == BAD
                and self.good_consumed - self.bad_consumed >= self.model.threshold
            ):
                self.state = GOOD
            return
        # FLIP_OPPOSITE
        flipped = False
        if self.state == GOOD and self.bad_consumed >= self.model.threshold:
            self.state = BAD
            flipped = True
        elif (
            not self.model.flip_oneway
            and self.state == BAD
            and self.good_consumed >= self.model.threshold
        ):
            self.state = GOOD
            flipped = True
        if flipped and self.model.flip_resets_counts:
            self.good_consumed = 0
            self.bad_consumed = 0


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #


class BotSimModel(Model):
    """BotSim：由人类与机器人组成、在网络上交换信息的小世界社会。

    参数对应论文的关键参数表：
      n_h         人类 agent 数量（实验中为 1000）
      alpha1      坏机器人占人类数量的比例
      alpha2      纠错机器人占坏机器人数量的比例
      alpha3      好机器人占坏机器人数量的比例
      p_g         生成信息的概率（0.4）
      p_c         消费一条收到信息的概率（0.8）
      p_p         传播一条信息的概率（0.8）
      threshold   人类状态变化的阈值 t（72）
      network_p   拓扑生成器使用的连边/重连概率（0.05）
      topology    网络拓扑名称，见 botsim.network（默认 "ws"）
      topology_kwargs 传给拓扑生成器的额外参数（例如 ws 的 k）
      max_ticks   若未收敛则最多运行多少 tick（100）
      propagate_mode "full"（默认）或 "generated_only"，见模块文档
      flip_resets_counts 人类翻转状态时是否重置曝光计数
      flip_oneway 是否只允许好→坏的翻转
      flip_rule   状态翻转规则："opposite" 或 "net"
    """

    def __init__(
        self,
        n_h: int = 1000,
        alpha1: float = 0.2,
        alpha2: float = 0.0,
        alpha3: float = 0.0,
        p_g: float = 0.4,
        p_c: float = 0.8,
        p_p: float = 0.8,
        threshold: int = 72,
        network_p: float = DEFAULT_PARAMS["network_p"],
        topology: str = DEFAULT_PARAMS["topology"],
        topology_kwargs: dict[str, Any] | None = None,
        max_ticks: int = 100,
        propagate_mode: str = PROPAGATE_FULL,
        flip_resets_counts: bool = True,
        flip_oneway: bool = False,
        flip_rule: str = FLIP_OPPOSITE,
        seed: int | None = None,
        rng: Any = None,
        placement: str = "clustered",
    ) -> None:
        if seed is not None and rng is not None:
            raise ValueError("seed 与 rng 只能传其一，不能同时传入")
        super().__init__(rng=seed if seed is not None else rng)

        # --- 参数 ---
        self.n_h = int(n_h)
        self.alpha1 = float(alpha1)
        self.alpha2 = float(alpha2)
        self.alpha3 = float(alpha3)
        self.p_g = float(p_g)
        self.p_c = float(p_c)
        self.p_p = float(p_p)
        self.threshold = int(threshold)
        self.network_p = float(network_p)
        self.topology = topology
        if topology_kwargs is None and topology == "ws":
            topology_kwargs = dict(DEFAULT_PARAMS["topology_kwargs"])  # 为复现论文而标定的配置（见 README）
        self.topology_kwargs = topology_kwargs or {}
        self.max_ticks = int(max_ticks)
        self.propagate_mode = propagate_mode
        self.flip_resets_counts = bool(flip_resets_counts)
        self.flip_oneway = bool(flip_oneway)
        self.flip_rule = flip_rule

        # --- agent 数量（alpha2/alpha3 是坏机器人数量的一定比例）---
        self.n_bad_bots = round(self.alpha1 * self.n_h)
        self.n_ic_bots = round(self.alpha2 * self.n_bad_bots)
        self.n_good_bots = round(self.alpha3 * self.n_bad_bots)
        n_nodes = self.n_h + self.n_bad_bots + self.n_ic_bots + self.n_good_bots

        # --- 结果指标 ---
        self.bad_human_majority_tick: int | None = None
        self.all_bad_tick: int | None = None
        # 诊断信息：总共转发的信息副本数（用于可行性检查）
        self.total_propagated = 0

        # --- 网络（静态）---
        net_seed = int(self.rng.integers(2**31 - 1))
        self.G = build_network(
            n_nodes,
            topology=self.topology,
            p=self.network_p,
            seed=net_seed,
            **self.topology_kwargs,
        )
        self.grid = NetworkGrid(self.G)

        # --- agent：先人类，再坏机器人、纠错机器人、好机器人 ---
        BotSimAgent.create_agents(self, self.n_h, kind=HUMAN)
        BotSimAgent.create_agents(self, self.n_bad_bots, kind=BAD_BOT)
        BotSimAgent.create_agents(self, self.n_ic_bots, kind=IC_BOT)
        BotSimAgent.create_agents(self, self.n_good_bots, kind=GOOD_BOT)
        positions = list(self.G.nodes)
        if placement == "random":
            self.random.shuffle(positions)
        elif placement != "clustered":
            raise ValueError(f"Unknown placement: {placement}")
        self.placement = placement
        for agent, node in zip(self.agents, positions, strict=True):
            self.grid.place_agent(agent, node)

        # --- 数据采集 ---
        self.datacollector = DataCollector(
            model_reporters={
                "n_good_humans": lambda m: m.count_humans(GOOD),
                "n_bad_humans": lambda m: m.count_humans(BAD),
                "bad_human_majority_tick": lambda m: m.bad_human_majority_tick,
                "all_bad_tick": lambda m: m.all_bad_tick,
            },
        )

    # ------------------------------------------------------------------ #
    # 辅助方法
    # ------------------------------------------------------------------ #
    def count_humans(self, state: str | None = None) -> int:
        """统计人类 agent 数量，可按状态过滤。"""
        if state is None:
            return sum(1 for a in self.agents if a.is_human)
        return sum(1 for a in self.agents if a.is_human and a.state == state)

    def update_metrics(self) -> None:
        """记录第一个“坏人类占多数”的 tick 与第一个“全员变坏”的 tick。"""
        n_good = self.count_humans(GOOD)
        n_bad = self.count_humans(BAD)
        if self.bad_human_majority_tick is None and n_bad > n_good:
            self.bad_human_majority_tick = self.steps
        if self.all_bad_tick is None and n_bad == self.n_h:
            self.all_bad_tick = self.steps

    # ------------------------------------------------------------------ #
    # 单步运行
    # ------------------------------------------------------------------ #
    def step(self) -> None:
        """运行一个 tick：生成、消费、传播、状态更新。"""
        self.agents.do("generate")
        self.agents.do("consume")
        self.agents.do("prepare_propagate")
        self.agents.do("clear_queues")
        self.agents.do("deliver_propagate")
        self.agents.do("update_state")

        self.update_metrics()
        self.datacollector.collect(self)

        # 注意：Mesa 3.5 会把 Model.step() 包装成事件驱动调度器，每次调用
        # 自动推进 self.steps/self.time 一个单位；这里不要再手动递增。

        # 终止条件：全员变坏，或达到 max_ticks
        if self.all_bad_tick is not None:
            self.running = False
        elif self.steps >= self.max_ticks:
            self.running = False

    # ------------------------------------------------------------------ #
    # 运行辅助
    # ------------------------------------------------------------------ #
    def run(self) -> None:
        """一直运行到终止（全员变坏或达到 max_ticks）。"""
        while self.running:
            self.step()

    def summary(self) -> dict[str, Any]:
        """返回本次运行结果的精简摘要。"""
        return {
            "n_h": self.n_h,
            "alpha1": self.alpha1,
            "alpha2": self.alpha2,
            "alpha3": self.alpha3,
            "n_bad_bots": self.n_bad_bots,
            "n_ic_bots": self.n_ic_bots,
            "n_good_bots": self.n_good_bots,
            "bad_human_majority_tick": self.bad_human_majority_tick,
            "all_bad_tick": self.all_bad_tick,
            "placement": self.placement,
            "converged": self.all_bad_tick is not None,
            "ticks": self.steps,
        }
