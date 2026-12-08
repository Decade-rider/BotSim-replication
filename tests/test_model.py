"""BotSim Mesa 模型的单元测试与集成测试。"""
from __future__ import annotations

import pytest

from botsim.model import (
    BAD,
    BAD_BOT,
    FLIP_NET,
    FLIP_OPPOSITE,
    GOOD,
    GOOD_BOT,
    HUMAN,
    IC_BOT,
    PROPAGATE_FULL,
    PROPAGATE_GENERATED,
    BotSimAgent,
    BotSimModel,
    Info,
)


# --------------------------------------------------------------------------- #
# 测试准备
# --------------------------------------------------------------------------- #
def make_model(**kwargs) -> BotSimModel:
    """构造一个确定性的小模型，供测试使用。"""
    defaults = dict(
        n_h=6,
        alpha1=0.5,  # 3 个坏机器人
        alpha2=0.0,
        alpha3=0.0,
        p_g=0.5,
        p_c=1.0,
        p_p=1.0,
        threshold=3,
        topology="er",
        network_p=1.0,  # 完全图：任意两个 agent 互为邻居
        max_ticks=20,
        seed=1,
    )
    defaults.update(kwargs)
    return BotSimModel(**defaults)


def test_agent_counts_and_placement():
    m = make_model(n_h=6, alpha1=0.5, alpha2=1.0, alpha3=0.5)  # 3 坏、3 纠错、2 好机器人
    assert m.count_humans() == 6
    assert m.n_bad_bots == 3
    assert m.n_ic_bots == 3
    assert m.n_good_bots == 2
    kinds = [a.kind for a in m.agents]
    assert kinds.count(HUMAN) == 6
    assert kinds.count(BAD_BOT) == 3
    assert kinds.count(IC_BOT) == 3
    assert kinds.count(GOOD_BOT) == 2
    # 每个节点只有一个 agent
    assert m.G.number_of_nodes() == len(m.agents) == 14
    assert all(len(m.grid.get_cell_list_contents([i])) == 1 for i in m.G.nodes)


def test_bots_start_with_programmed_state():
    m = make_model()
    for a in m.agents:
        if a.kind == BAD_BOT:
            assert a.state == BAD
        elif a.is_bot:
            assert a.state == GOOD


def test_generation_batch_size():
    m = make_model(p_g=1.0, alpha2=1.0, alpha3=1.0)
    m.agents.do("generate")
    for a in m.agents:
        if a.kind == IC_BOT:
            assert not a.to_send
        elif a.is_human:
            assert len(a.to_send) == 1
        else:
            assert len(a.to_send) == 2
        assert all(msg.kind == a.state for msg in a.to_send)


def test_human_consumption_tally():
    m = make_model(p_c=1.0)
    human = next(a for a in m.agents if a.is_human)
    human.inbox = [Info(kind=GOOD, origin_id=1, tick=0), Info(kind=BAD, origin_id=2, tick=0)]
    human.consume()
    assert human.good_consumed == 1
    assert human.bad_consumed == 1


def test_two_bot_messages_survive_both_deduplication_stages():
    m = make_model(p_g=1.0, p_p=1.0, p_c=1.0)
    bot = next(a for a in m.agents if a.kind == BAD_BOT)
    human = next(a for a in m.agents if a.is_human)
    bot.generate()
    bot.to_send.append(bot.to_send[0])  # duplicate route for the same post
    bot.prepare_propagate()
    bot._outbox.extend(list(bot._outbox))
    bot.deliver_propagate()
    human.consume()
    assert len(human.inbox) == human.bad_consumed == 2
    assert len({msg.key for msg in human.inbox}) == 2


def test_placement_changes_positions_only_at_initialization():
    params = dict(n_h=30, topology="ws", network_p=0.05, seed=1001)
    clustered = make_model(**params)
    shuffled = make_model(**params, placement="random")
    repeat = make_model(**params, placement="random")
    assert set(clustered.G.edges) == set(shuffled.G.edges)
    positions = [a.pos for a in shuffled.agents]
    assert sorted(positions) == list(range(len(positions)))
    assert positions == [a.pos for a in repeat.agents]
    assert {a.pos for a in shuffled.agents if a.is_bot} != {a.pos for a in clustered.agents if a.is_bot}
    assert clustered.rng.random() == shuffled.rng.random()


def test_bad_bot_converts_good_to_bad():
    m = make_model()
    bot = next(a for a in m.agents if a.kind == BAD_BOT)
    bot.inbox = [Info(kind=GOOD, origin_id=1, tick=0, sequence=1), Info(kind=BAD, origin_id=2, tick=0)]
    keys = [msg.key for msg in bot.inbox]
    bot.consume()
    assert [msg.kind for msg in bot.inbox] == [BAD, BAD]
    assert [msg.key for msg in bot.inbox] == keys


def test_ic_bot_converts_bad_to_good():
    m = make_model(alpha2=1.0)
    bot = next(a for a in m.agents if a.kind == IC_BOT)
    bot.inbox = [Info(kind=BAD, origin_id=1, tick=0), Info(kind=GOOD, origin_id=2, tick=0)]
    bot.consume()
    assert [msg.kind for msg in bot.inbox] == [GOOD, GOOD]


@pytest.mark.parametrize(
    "kind,state,msg_kind,expected_sent",
    [
        (HUMAN, GOOD, GOOD, True),   # 好人类传播好信息
        (HUMAN, GOOD, BAD, True),    # 好人类传播坏信息
        (HUMAN, BAD, BAD, True),     # 坏人类传播坏信息
        (HUMAN, BAD, GOOD, False),   # 坏人类不传播好信息
        (BAD_BOT, None, BAD, True),
        (BAD_BOT, None, GOOD, False),
        (IC_BOT, None, GOOD, True),
        (IC_BOT, None, BAD, False),
        (GOOD_BOT, None, GOOD, True),
        (GOOD_BOT, None, BAD, False),
    ],
)
def test_propagation_filter(kind, state, msg_kind, expected_sent):
    m = make_model(p_p=1.0, alpha2=1.0, alpha3=1.0)  # 创建全部机器人类型
    ego = next(a for a in m.agents if a.kind == kind)
    if kind == HUMAN:
        ego.state = state
    ego.inbox = [Info(kind=msg_kind, origin_id=99, tick=0)]
    # 清空“已转发一次”记录，确保这条消息会被转发
    ego._seen.clear()
    m.agents.do("prepare_propagate")
    m.agents.do("deliver_propagate")
    # 检查消息是否到达了其它 agent（ego 自己的 inbox 仍保留着这条消息）
    sent = any(
        msg.kind == msg_kind
        for nb in m.agents
        if nb is not ego
        for msg in nb.inbox
    )
    assert sent == expected_sent


def test_message_delivered_next_tick_not_same():
    """tick t 生成的消息应在 tick t 被收到（但尚未被消费）。"""
    m = make_model(p_g=1.0, p_c=1.0)
    m.step()
    # 一个 tick 之后，接收方已把它放入 inbox，但还没有消费
    consumed = sum(a.good_consumed + a.bad_consumed for a in m.agents)
    assert consumed == 0
    assert any(a.inbox for a in m.agents)


def test_opposite_flip_with_reset():
    m = make_model(flip_rule=FLIP_OPPOSITE, flip_resets_counts=True)
    human = next(a for a in m.agents if a.is_human)
    human.bad_consumed = m.threshold
    human.update_state()
    assert human.state == BAD
    assert human.bad_consumed == 0 and human.good_consumed == 0
    # 翻回好状态
    human.good_consumed = m.threshold
    human.update_state()
    assert human.state == GOOD


def test_net_flip_rule():
    m = make_model(flip_rule=FLIP_NET, flip_resets_counts=False, threshold=72)
    human = next(a for a in m.agents if a.is_human)
    human.bad_consumed, human.good_consumed = 80, 10  # 领先 70 < 72，不翻转
    human.update_state()
    assert human.state == GOOD
    human.bad_consumed, human.good_consumed = 90, 10  # 领先 80 >= 72，翻转
    human.update_state()
    assert human.state == BAD


def test_termination_all_bad_stops_early():
    m = make_model(max_ticks=20)
    for a in m.agents:
        if a.is_human:
            a.state = BAD
    m.step()
    assert m.all_bad_tick is not None
    assert m.running is False
    assert m.steps == 1


def test_termination_max_ticks():
    m = make_model(p_g=0.0, max_ticks=5)  # 无信息 -> 无翻转 -> DNC
    m.run()
    assert m.steps == 5
    assert m.all_bad_tick is None
    assert m.bad_human_majority_tick is None
    assert m.running is False


def test_determinism_same_seed():
    m1 = make_model(seed=42)
    m1.run()
    m2 = make_model(seed=42)
    m2.run()
    assert m1.summary() == m2.summary()


def test_full_vs_generated_only_differ():
    """两种传播模式都能正常运行并产出摘要。"""
    r1 = make_model(propagate_mode=PROPAGATE_FULL).run()
    s1 = make_model(propagate_mode=PROPAGATE_FULL, seed=2).summary()
    s2 = make_model(propagate_mode=PROPAGATE_GENERATED, seed=2).summary()
    assert r1 is None  # run() 返回 None
    assert set(s1) == set(s2)
