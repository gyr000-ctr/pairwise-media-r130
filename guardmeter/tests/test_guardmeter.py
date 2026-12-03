"""guardmeter 题面约束的系统化验收测试（仅标准库 + pytest）。

逐条覆盖题面约束：

1. 必须按攻击方向与格挡朝向计算有效格挡角（圆周最短角距离 + 锥半角）；
2. 有效格挡必须同时消耗耐力与累积削韧（逐次可测，结算报告 + 查询方法）；
3. 耐力不足时格挡失败并转为全额伤害（不产生任何消耗 / 累积）；
4. 削韧达到上限必须破防并清空耐力（事件、状态、数值均可测）；
5. 连续格挡时削韧累积单调不减（不破防序列 + 跨破防终身合计）；
6. 10 万次更新 <= 400 ms；
7. 非法朝向（InvalidDirectionError）与非法耐力上限
   （InvalidStaminaError）可区分报错，且都兼容 ValueError。

注意：本文件所有用例都在**同一个实例**上完成“动作 -> 查询”，
这是题面约束的正确测法；``test_core.py`` 中生成式冒烟用例的
双工厂写法由该文件自身的接线修正处理。
"""

import math
import random
import time

import pytest

import guardmeter
from guardmeter import (
    BreakEvent,
    GuardMeter,
    GuardMeterError,
    InvalidArcError,
    InvalidDamageError,
    InvalidDirectionError,
    InvalidPoiseError,
    InvalidStaminaError,
)

PI = math.pi
TWO_PI = 2.0 * PI


def _meter(**kw):
    """题面冒烟工厂同款默认参数：耐力 100 / 半角 1.57 / 削韧上限 50。"""
    kw.setdefault("stamina", 100.0)
    kw.setdefault("arc", 1.57)
    kw.setdefault("poise", 50.0)
    return GuardMeter(**kw)


# --------------------------------------------------------------------------- #
# 1. 方向格挡：有效格挡角
# --------------------------------------------------------------------------- #

def test_aligned_attack_is_effective_block():
    g = _meter()
    r = g.block(0.0, 10.0)
    assert isinstance(r, dict)
    assert r["blocked"] is True
    assert r["success"] is True
    assert r["reason"] == "blocked"
    assert r["angle"] == pytest.approx(0.0, abs=1e-12)
    assert r["effective_angle"] == r["angle"]
    assert g.stamina() < 100.0
    assert g.poise() > 0.0


def test_effective_angle_is_shortest_circular_distance():
    g = GuardMeter(100.0, PI / 2.0, 50.0, facing=0.0)
    assert g.effective_angle(0.0) == pytest.approx(0.0, abs=1e-12)
    assert g.effective_angle(PI / 4.0) == pytest.approx(PI / 4.0)
    assert g.effective_angle(PI / 2.0) == pytest.approx(PI / 2.0)
    assert g.effective_angle(PI) == pytest.approx(PI)
    assert g.effective_angle(-PI / 2.0) == pytest.approx(PI / 2.0)
    # 圆周缠绕：2π-0.2 与 -0.2 都距离朝向 0 为 0.2
    assert g.effective_angle(TWO_PI - 0.2) == pytest.approx(0.2, abs=1e-12)
    assert g.effective_angle(-0.2) == pytest.approx(0.2, abs=1e-12)


def test_block_cone_boundary_is_inclusive():
    g = GuardMeter(100.0, PI / 2.0, 50.0)
    # 恰好等于半角：边界算有效格挡（<=）
    r_edge = g.block(PI / 2.0, 1.0)
    assert r_edge["blocked"] is True
    assert r_edge["angle"] <= g.arc() + 1e-15

    # 超出边界一点点：方向不合格
    g2 = GuardMeter(100.0, PI / 2.0, 50.0)
    r_out = g2.block(PI / 2.0 + 1e-9, 1.0)
    assert r_out["blocked"] is False
    assert r_out["reason"] == "out_of_arc"
    assert r_out["angle"] > g2.arc()


def test_opposite_direction_block_fails_without_any_cost():
    # 对应原冒烟 angle 用例的语义：3.14 ≈ π，在 1.57 锥之外
    g = _meter()
    r = g.block(3.14, 10.0)
    assert r["blocked"] is False
    assert r["reason"] == "out_of_arc"
    assert r["angle"] == pytest.approx(3.14, abs=1e-12)
    # 方向失败：耐力逐位不变（恰好 100.0），削韧保持 0
    assert g.stamina() == 100.0
    assert isinstance(g.stamina(), float)
    assert g.poise() == 0.0
    # 格挡失败 -> 全额伤害
    assert r["damage_taken"] == 10.0
    assert r["damage_blocked"] == 0.0
    assert g.stats()["fail_out_of_arc"] == 1


def test_custom_facing_rotates_the_block_cone():
    # 格挡朝向转到 π（面向 -x）：来自 π 方向的攻击合格，来自 0 的不合格
    g = GuardMeter(100.0, PI / 2.0, 50.0, facing=PI)
    assert g.facing() == pytest.approx(PI)

    r_ok = g.block(PI, 10.0)
    assert r_ok["blocked"] is True
    assert r_ok["angle"] == pytest.approx(0.0, abs=1e-12)
    assert g.stamina() < 100.0

    g2 = GuardMeter(100.0, PI / 2.0, 50.0, facing=PI)
    r_bad = g2.block(0.0, 10.0)
    assert r_bad["blocked"] is False
    assert r_bad["reason"] == "out_of_arc"
    assert g2.stamina() == 100.0

    # set_facing 持久改变朝向；block 的 facing 覆盖只影响当次
    g2.set_facing(0.0)
    assert g2.facing() == 0.0
    assert g2.block(0.0, 1.0)["blocked"] is True
    r_override = g2.block(PI, 1.0, facing=PI)
    assert r_override["blocked"] is True
    assert g2.facing() == 0.0  # 覆盖不改持久朝向


def test_report_direction_is_normalized_to_unit_circle():
    g = _meter()
    r = g.block(TWO_PI + 0.3, 1.0)
    assert r["blocked"] is True  # 最短角距离 0.3 <= 1.57
    assert 0.0 <= r["direction"] < TWO_PI
    assert r["direction"] == pytest.approx(0.3, abs=1e-12)


# --------------------------------------------------------------------------- #
# 2. 有效格挡同时消耗耐力与累积削韧（逐次可测）
# --------------------------------------------------------------------------- #

def test_successful_block_consumes_both_stamina_and_poise():
    g = _meter()  # 默认系数：耐力消耗 = dmg*0.1，削韧累积 = dmg*0.1
    r = g.block(0.0, 10.0)

    assert r["stamina_cost"] == pytest.approx(1.0)
    assert r["poise_gain"] == pytest.approx(1.0)
    assert r["stamina_before"] == 100.0
    assert r["stamina_after"] == pytest.approx(99.0)
    assert r["poise_before"] == 0.0
    assert r["poise_after"] == pytest.approx(1.0)

    # 查询方法与报告一致，且类型为 float
    assert g.stamina() == pytest.approx(99.0)
    assert g.poise() == pytest.approx(1.0)
    assert isinstance(g.stamina(), float)
    assert isinstance(g.poise(), float)
    # 有效格挡完全免伤
    assert r["damage_taken"] == 0.0
    assert r["damage_blocked"] == 10.0


def test_costs_accumulate_step_by_step():
    g = _meter()
    for i in range(1, 6):  # 5 次 dmg=10：每次耐力 -1、削韧 +1
        r = g.block(0.0, 10.0)
        assert r["blocked"] is True
        assert g.stamina() == pytest.approx(100.0 - i)
        assert g.poise() == pytest.approx(float(i))
        assert r["stamina_after"] == pytest.approx(100.0 - i)
        assert r["poise_after"] == pytest.approx(float(i))
    st = g.stats()
    assert st["valid_blocks"] == 5
    assert st["stamina_spent"] == pytest.approx(5.0)
    assert st["poise_total"] == pytest.approx(5.0)


def test_zero_damage_block_is_valid_noop():
    g = _meter()
    r = g.block(0.0, 0.0)
    assert r["blocked"] is True
    assert r["stamina_cost"] == 0.0
    assert r["poise_gain"] == 0.0
    assert g.stamina() == 100.0
    assert g.poise() == 0.0


# --------------------------------------------------------------------------- #
# 3. 耐力不足 -> 格挡失败 + 全额伤害
# --------------------------------------------------------------------------- #

def test_insufficient_stamina_fails_with_full_damage():
    # 耐力上限 1，消耗系数 1.0：dmg=10 需要 10 耐力，远远不足
    g = GuardMeter(1.0, 1.57, 100.0, stamina_cost_rate=1.0)
    r = g.block(0.0, 10.0)

    assert r["blocked"] is False
    assert r["reason"] == "insufficient_stamina"
    assert r["damage_taken"] == 10.0          # 全额伤害
    assert r["damage_blocked"] == 0.0
    # 失败格挡不扣耐力、不累积削韧
    assert g.stamina() == 1.0
    assert g.poise() == 0.0
    assert g.stats()["fail_insufficient_stamina"] == 1
    assert g.stats()["damage_taken"] == 10.0


def test_stamina_exactly_at_cost_boundary_succeeds():
    # 所需消耗恰好等于当前耐力：判定为够（< 才失败）
    g = GuardMeter(10.0, 1.57, 100.0, stamina_cost_rate=1.0)
    r = g.block(0.0, 10.0)
    assert r["blocked"] is True
    assert g.stamina() == pytest.approx(0.0)
    assert g.stats()["fail_insufficient_stamina"] == 0


def test_drain_then_fail_then_regen_allows_blocking_again():
    g = GuardMeter(
        5.0, 1.57, 100.0,
        stamina_cost_rate=1.0,
        stamina_regen=10.0,
        regen_delay=0.0,
    )
    assert g.block(0.0, 5.0)["blocked"] is True   # 耐力 5 -> 0
    assert g.stamina() == pytest.approx(0.0)

    r = g.block(0.0, 1.0)                          # 需要 1，耐力 0
    assert r["blocked"] is False
    assert r["reason"] == "insufficient_stamina"
    assert r["damage_taken"] == 1.0

    g.tick(1.0)                                    # 恢复 10/s，钳到上限 5
    assert g.stamina() == pytest.approx(5.0, abs=1e-9)
    assert g.block(0.0, 5.0)["blocked"] is True


def test_regen_respects_delay_and_caps_at_max():
    g = GuardMeter(
        100.0, 1.57, 50.0,
        stamina_cost_rate=1.0,   # dmg=10 -> 耗 10
        stamina_regen=10.0,
        regen_delay=1.0,
    )
    g.block(0.0, 10.0)                            # 耐力 90，末次行动 t=0
    g.tick(0.5)                                   # 延迟窗口内不恢复
    assert g.stamina() == pytest.approx(90.0)
    g.tick(0.5)                                   # 恰好到 t=1，恢复时长 0
    assert g.stamina() == pytest.approx(90.0)
    g.tick(1.0)                                   # 恢复 1s * 10 = 10 -> 100（钳制）
    assert g.stamina() == pytest.approx(100.0, abs=1e-9)
    assert g.stats()["stamina_regained"] == pytest.approx(10.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# 4. 削韧达上限 -> 破防 + 清空耐力
# --------------------------------------------------------------------------- #

def test_oversized_hit_breaks_and_clears_stamina():
    g = _meter()  # cap=50，gain rate=0.1：dmg=1000 -> 削韧 +100
    r = g.block(0.0, 1000.0)

    assert r["break_triggered"] is True
    assert r["broken"] is True
    assert r["reason"] == "guard_break"
    assert g.broken() is True                      # 必须是字面 bool True
    assert isinstance(g.broken(), bool)
    assert g.stamina() == 0.0                     # 破防清空耐力
    assert g.poise() == 0.0                        # 削韧放电清零
    assert g.breaks() == 1
    assert isinstance(g.breaks(), int)

    ev = g.last_break()
    assert isinstance(ev, BreakEvent)
    assert ev.seq == 1
    assert ev.threshold == pytest.approx(50.0)
    assert ev.accumulated == pytest.approx(100.0)
    assert ev.overflow == pytest.approx(50.0)
    assert ev.overflow == pytest.approx(
        ev.accumulated - ev.threshold, abs=1e-12
    )
    assert g.events() == [ev]
    assert g.poise_total() == pytest.approx(100.0)


def test_break_triggers_exactly_at_cap_with_small_steps():
    # gain rate=0.5、每击 dmg=10 -> 每次 +5；cap=50 -> 第 10 击恰好破防
    g = GuardMeter(
        100.0, 1.57, 50.0,
        poise_gain_rate=0.5,
        stamina_cost_rate=0.0,   # 隔离耐力变量：破防仍必须清空耐力
    )
    for i in range(1, 10):
        r = g.block(0.0, 10.0)
        assert r["break_triggered"] is False
        assert g.broken() is False
        assert g.breaks() == 0
        assert g.poise() == pytest.approx(5.0 * i)

    r = g.block(0.0, 10.0)                        # 第 10 击：50 == 上限
    assert r["break_triggered"] is True
    assert g.breaks() == 1
    assert g.broken() is True
    assert g.stamina() == 0.0                     # 即使本击耐力消耗为 0 也清空
    assert g.last_break().overflow == pytest.approx(0.0, abs=1e-12)


def test_below_cap_never_breaks():
    g = _meter()  # 每击 dmg=10 -> 削韧 +1、耐力 -1；连打 49 次
    for _ in range(49):
        g.block(0.0, 10.0)
    assert g.poise() == pytest.approx(49.0)
    assert g.broken() is False
    assert g.breaks() == 0
    assert g.stamina() == pytest.approx(51.0)     # 100 - 49


def test_blocks_after_break_fail_with_full_damage():
    g = _meter()
    g.block(0.0, 1000.0)                          # 破防、耐力 0
    assert g.broken() is True

    r = g.block(0.0, 7.0)
    assert r["blocked"] is False
    assert r["reason"] == "guard_broken"
    assert r["damage_taken"] == 7.0
    assert g.stamina() == 0.0
    assert g.stats()["fail_guard_broken"] == 1


def test_break_recovers_after_stamina_refills():
    g = GuardMeter(
        100.0, 1.57, 50.0,
        stamina_regen=100.0,
        regen_delay=0.0,
    )
    g.block(0.0, 1000.0)                          # 破防清耐力
    assert g.broken() is True
    assert g.stamina() == 0.0

    g.tick(1.0)                                   # 100/s * 1s 回满
    assert g.stamina() == pytest.approx(100.0, abs=1e-9)
    assert g.broken() is False                    # 耐力回满解除破防态

    r = g.block(0.0, 10.0)
    assert r["blocked"] is True
    assert g.breaks() == 1                        # 历史破防次数保留


# --------------------------------------------------------------------------- #
# 5. 连续格挡削韧单调不减
# --------------------------------------------------------------------------- #

def test_poise_monotonic_during_consecutive_blocks():
    g = GuardMeter(1000.0, 1.57, 100000.0)        # 极高上限，序列内绝不破防
    values = [g.poise()]
    for _ in range(300):
        g.block(0.0, 1.0)                         # 每次 +0.1
        values.append(g.poise())

    assert len(values) == 301
    for prev, cur in zip(values, values[1:]):
        assert cur >= prev - 1e-15                # 单调不减
    assert values[-1] == pytest.approx(30.0)
    # 逐次增量恒定且可测
    assert all(abs(b - a - 0.1) < 1e-12 for a, b in zip(values, values[1:]))


def test_poise_monotonic_under_mixed_directions_and_random_damage():
    rng = random.Random(20261204)
    g = GuardMeter(1e9, 1.57, 1e9)
    dirs = [0.0, 0.4, -0.4, 1.5, PI / 2.0, 3.14]
    prev = 0.0
    for _ in range(500):
        g.block(rng.choice(dirs), rng.uniform(0.5, 5.0))
        cur = g.poise()
        assert cur >= prev - 1e-12                # 方向失败时不变，成功时增加
        prev = cur


def test_cumulative_poise_total_monotonic_across_breaks():
    # 小上限 + 零耐力消耗：会多次破防；当前削韧周期清零且破防后需 tick
    # 回满耐力才能再次格挡，但终身削韧合计在每个有效格挡上严格递增。
    g = GuardMeter(
        100.0, 1.57, 10.0,
        poise_gain_rate=1.0,
        stamina_cost_rate=0.0,
        stamina_regen=100.0,
        regen_delay=0.0,
    )
    totals = [g.poise_total()]
    for _ in range(30):                            # 每击 dmg=4 -> +4
        r = g.block(0.0, 4.0)
        totals.append(g.poise_total())
        if r["break_triggered"]:
            g.tick(1.0)                            # 回满耐力、解除破防态

    for a, b in zip(totals, totals[1:]):
        assert b > a                               # 每击都有效，合计严格递增
    assert g.breaks() == 10                        # 每 3 击（4+4+4=12）破一次
    assert g.poise_total() == pytest.approx(120.0)
    assert len(g.events()) == 10
    assert [e.seq for e in g.events()] == list(range(1, 11))


# --------------------------------------------------------------------------- #
# 6. 性能：10 万次更新 <= 400 ms
# --------------------------------------------------------------------------- #

def test_performance_100k_block_and_tick_under_400ms():
    g = GuardMeter(
        1e9, 1.57, 1e12,
        stamina_cost_rate=0.1,
        stamina_regen=0.0,
    )
    start = time.perf_counter()
    for i in range(100_000):
        g.block(0.0, 1.0)
        g.tick(0.01)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert g.blocks() == 100_000
    assert elapsed_ms <= 400.0, f"100k updates took {elapsed_ms:.1f} ms (>400 ms)"


def test_performance_100k_blocks_under_400ms():
    g = GuardMeter(1e12, 1.57, 1e12)
    start = time.perf_counter()
    for _ in range(100_000):
        g.block(0.0, 1.0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms <= 400.0, f"100k blocks took {elapsed_ms:.1f} ms (>400 ms)"


# --------------------------------------------------------------------------- #
# 7. 非法朝向 / 非法耐力上限：可区分报错
# --------------------------------------------------------------------------- #

def test_invalid_direction_raises_distinct_error():
    g = _meter()
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(InvalidDirectionError):
            g.block(bad, 1.0)
        with pytest.raises(InvalidDirectionError):
            g.effective_angle(bad)
    with pytest.raises(InvalidDirectionError):
        g.block("front", 1.0)                     # 非数值朝向
    with pytest.raises(InvalidDirectionError):
        g.set_facing(float("nan"))
    # 同时兼容旧式 ValueError 捕获
    with pytest.raises(ValueError):
        g.block(float("nan"), 1.0)


def test_invalid_stamina_cap_raises_distinct_error():
    for bad in (0.0, -1.0, float("nan"), float("inf"), "100"):
        with pytest.raises(InvalidStaminaError):
            GuardMeter(bad, 1.57, 50.0)
    with pytest.raises(ValueError):
        GuardMeter(0.0, 1.57, 50.0)               # 原冒烟 bad_stamina


def test_direction_and_stamina_errors_are_distinguishable():
    assert issubclass(InvalidDirectionError, GuardMeterError)
    assert issubclass(InvalidStaminaError, GuardMeterError)
    assert issubclass(InvalidDirectionError, ValueError)
    assert issubclass(InvalidStaminaError, ValueError)
    assert not issubclass(InvalidDirectionError, InvalidStaminaError)
    assert not issubclass(InvalidStaminaError, InvalidDirectionError)

    # 分别捕获互不误捕
    direction_seen = stamina_seen = False
    try:
        GuardMeter(0.0, 1.57, 50.0)
    except InvalidStaminaError:
        stamina_seen = True
    except InvalidDirectionError:
        direction_seen = True
    assert stamina_seen and not direction_seen

    g = _meter()
    direction_seen = stamina_seen = False
    try:
        g.block(float("nan"), 1.0)
    except InvalidDirectionError:
        direction_seen = True
    except InvalidStaminaError:
        stamina_seen = True
    assert direction_seen and not stamina_seen


def test_invalid_arc_poise_and_damage():
    with pytest.raises(InvalidArcError):
        GuardMeter(100.0, 0.0, 50.0)              # 原冒烟 bad_arc
    with pytest.raises(InvalidArcError):
        GuardMeter(100.0, -0.1, 50.0)
    with pytest.raises(InvalidArcError):
        GuardMeter(100.0, float("nan"), 50.0)
    with pytest.raises(InvalidPoiseError):
        GuardMeter(100.0, 1.57, 0.0)
    with pytest.raises(InvalidPoiseError):
        GuardMeter(100.0, 1.57, -5.0)

    g = _meter()
    with pytest.raises(InvalidDamageError):
        g.block(0.0, -1.0)                        # 原冒烟 bad_dmg
    with pytest.raises(InvalidDamageError):
        g.block(0.0, float("nan"))
    with pytest.raises(ValueError):
        g.block(0.0, float("inf"))

    with pytest.raises(GuardMeterError):
        g.tick(float("nan"))
    with pytest.raises(GuardMeterError):
        g.tick(-0.5)
    with pytest.raises(GuardMeterError):
        GuardMeter(100.0, 1.57, 50.0, stamina_cost_rate=-1.0)


def test_constructor_exposes_public_names():
    assert guardmeter.GuardMeter is GuardMeter
    assert callable(GuardMeter)
    g = _meter()
    assert g.stamina_max() == 100.0
    assert g.poise_max() == 50.0
    assert g.arc() == 1.57
    assert g.facing() == 0.0


# --------------------------------------------------------------------------- #
# 类型、确定性与快照
# --------------------------------------------------------------------------- #

def test_return_types_are_stable():
    g = _meter()
    r = g.block(0.0, 1.0)
    assert isinstance(r, dict)
    assert isinstance(g.stamina(), float)
    assert isinstance(g.poise(), float)
    assert isinstance(g.broken(), bool)
    assert isinstance(g.breaks(), int)
    assert isinstance(g.blocks(), int)
    assert isinstance(g.events(), list)
    assert g.last_break() is None
    snap = g.stats()
    assert isinstance(snap, dict)
    assert isinstance(snap["stamina"], float)
    assert isinstance(snap["broken"], bool)


def test_deterministic_replay():
    def replay():
        g = GuardMeter(100.0, 1.57, 50.0, stamina_regen=5.0, regen_delay=0.2)
        reports = []
        reports.append(g.block(0.0, 10.0))
        g.tick(0.3)
        reports.append(g.block(0.4, 20.0))
        g.tick(0.7)
        reports.append(g.block(3.14, 15.0))  # 方向失败
        g.tick(2.0)
        return g.stats(), [
            (r["reason"], r["blocked"], r["stamina_after"], r["poise_after"],
             r["damage_taken"], r["break_triggered"])
            for r in reports
        ]

    assert replay() == replay()


def test_stats_snapshot_tracks_all_outcomes():
    # 耐力消耗系数置 0：避免前一击把耐力打到不足以支付 1000 重击的消耗，
    # 从而让三条路径（有效 / 方向失败 / 破防）在同一实例上都被走到。
    g = GuardMeter(100.0, 1.57, 50.0, stamina_cost_rate=0.0)
    g.block(0.0, 10.0)       # 有效
    g.block(3.14, 10.0)      # 方向失败
    g.block(0.0, 1000.0)      # 破防（削韧 +100 >= 50）
    snap = g.stats()
    assert snap["blocks"] == 3
    assert snap["valid_blocks"] == 2
    assert snap["fail_out_of_arc"] == 1
    assert snap["breaks"] == 1
    assert snap["broken"] is True
    assert snap["stamina"] == 0.0
    assert snap["damage_in"] == pytest.approx(1020.0)
    # 方向失败的 10 点全额承伤；两次有效格挡完全免伤
    assert snap["damage_taken"] == pytest.approx(10.0)
    assert snap["damage_blocked"] == pytest.approx(1010.0)
