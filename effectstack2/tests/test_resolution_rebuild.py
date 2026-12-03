"""消解口径一致性、随机对照与“移除后全量重建”等价性测试。

独立参照实现 ``brute_force`` 用最直白的方式重放操作日志：
维护当前效果字典 -> 按 (优先级降序, 加入序升序) 排序 -> 逐组取首条 ->
逐效果递归累加。被测实现的 ``total()`` / ``active()`` / ``stack()``
必须与该参照在 1e-9 内一致。
"""

import random

import pytest

from effectstack2 import EffectStack2

TOL = 1e-9


def brute_force(ops):
    """逐操作重放，返回 (total, active_names, stack_names)。

    ops 元素：``("push", name, prio, group, value)`` 或
    ``("remove", name)``。同名再次 push 视为替换并刷新加入序号，
    与被测实现的 name 唯一身份语义一致。
    """
    current = {}  # name -> [name, prio, group, value, seq]
    seq = 0
    for op in ops:
        if op[0] == "push":
            _, name, prio, group, value = op
            current[name] = [name, prio, group, float(value), seq]
            seq += 1
        else:
            current.pop(op[1], None)

    ordered = sorted(
        current.values(), key=lambda rec: (-float(rec[1]), rec[4])
    )
    stack_names = [rec[0] for rec in ordered]

    active_names = []
    seen_groups = set()
    total = 0.0
    for name, prio, group, value, _sq in ordered:
        if group in seen_groups:
            continue
        seen_groups.add(group)
        active_names.append(name)
        total += value  # 逐效果递归应用：acc = acc + value
    return total, active_names, stack_names


def _random_ops(rnd, max_names=40, max_steps=400):
    names = [f"e{j}" for j in range(rnd.randint(1, max_names))]
    ops = []
    for _ in range(rnd.randint(50, max_steps)):
        if rnd.random() < 0.65:
            ops.append((
                "push",
                rnd.choice(names),
                rnd.randint(0, 6),
                f"g{rnd.randint(0, 4)}",
                rnd.uniform(-20.0, 20.0),
            ))
        else:
            ops.append(("remove", rnd.choice(names)))
    return ops


def _apply_ops(es, ops):
    for op in ops:
        if op[0] == "push":
            _, name, prio, group, value = op
            es.push(name, prio, group, value)
        else:
            es.remove(op[1])


def test_total_matches_recursive_reference_on_random_sequences():
    rnd = random.Random(20261204)
    worst = 0.0
    for trial in range(300):
        ops = _random_ops(rnd)
        es = EffectStack2()
        _apply_ops(es, ops)

        ref_total, ref_active, ref_stack = brute_force(ops)

        # 先问 total：走增量热路径（不触发物化重算），检验浮点口径
        got_total = es.total()
        worst = max(worst, abs(got_total - ref_total))
        assert abs(got_total - ref_total) <= TOL, (
            f"trial {trial}: total={got_total!r} ref={ref_total!r} "
            f"diff={abs(got_total - ref_total):.3e}"
        )
        # 视图与顺序必须逐名一致
        assert es.active_names() == ref_active, trial
        assert es.names() == ref_stack, trial
        # 显式全量重建后仍一致
        assert abs(es.rebuild() - ref_total) <= TOL, trial

    assert worst < TOL  # 实际误差通常在 1e-12 量级


def test_long_random_sequence_stays_within_tolerance():
    rnd = random.Random(424242)
    ops = _random_ops(rnd, max_names=400, max_steps=4000)
    es = EffectStack2()
    _apply_ops(es, ops)
    ref_total, ref_active, ref_stack = brute_force(ops)
    assert abs(es.total() - ref_total) <= TOL
    assert es.active_names() == ref_active
    assert es.names() == ref_stack


def test_remove_then_recompute_matches_full_rebuild():
    es = EffectStack2()
    seed_data = [
        ("a", 3, "g1", 1.0),
        ("b", 5, "g1", 2.0),   # g1 冠军，移除后 a 复出
        ("c", 2, "g2", 4.0),
        ("d", 7, "g2", 8.0),  # g2 冠军
        ("e", 9, "g3", -1.0),  # g3 唯一效果，移除后整组消失
    ]
    for name, prio, group, value in seed_data:
        es.push(name, prio, group, value)

    assert es.remove("b") is True
    assert es.remove("e") is True
    assert es.remove("missing") is False

    # 用幸存效果在全新栈上全量重建
    fresh = EffectStack2()
    for name, prio, group, value in seed_data:
        if name not in ("b", "e"):
            fresh.push(name, prio, group, value)

    assert abs(es.total() - fresh.total()) <= TOL
    assert es.active_names() == fresh.active_names()
    assert es.names() == fresh.names()
    # 手算：g1 剩 a=1.0；g2 冠军 d=8.0；g3 已空 => 9.0
    assert es.total() == pytest.approx(9.0, abs=TOL)
    # 再次移除 g2 冠军 d 后，c 成为冠军
    assert es.remove("d") is True
    assert es.total() == pytest.approx(1.0 + 4.0, abs=TOL)
    assert es.active_names() == ["a", "c"]  # 优先级 3 > 2


def test_remove_all_effects_returns_zero_and_empty_views():
    es = EffectStack2()
    for i in range(50):
        es.push(f"e{i}", i % 5, f"g{i % 3}", float(i))
    for i in range(50):
        assert es.remove(f"e{i}") is True
    assert es.total() == 0.0
    assert es.active() == []
    assert es.stack() == []
    assert len(es) == 0
    # 移除后再入栈仍正常（序号继续增长，稳定序不串）
    es.push("new", 10, "g", 7.0)
    assert es.total() == pytest.approx(7.0)
    assert es.active_names() == ["new"]


def test_same_name_repush_replaces_effect():
    es = EffectStack2()
    es.push("a", 1, "g", 1.0)
    es.push("a", 9, "g", 2.0)  # 同名替换：新优先级压制同组旧定义
    assert len(es) == 1
    assert es.total() == pytest.approx(2.0)
    assert [e.name for e in es.stack()] == ["a"]
    assert es.remove("a") is True
    assert es.total() == 0.0


def test_instances_are_independent():
    first = EffectStack2()
    second = EffectStack2()
    first.push("x", 1, "g", 10.0)
    assert first.total() == pytest.approx(10.0)
    assert second.total() == 0.0
    assert second.active() == []
    second.push("x", 2, "g", 20.0)
    assert first.total() == pytest.approx(10.0)
    assert second.total() == pytest.approx(20.0)


def test_deterministic_across_repeated_runs():
    def build():
        es = EffectStack2()
        es.push("a", 1, "g", 1.0)
        es.push("b", 5, "g", 3.0)
        return es.total(), es.active_names()
    assert build() == build() == (3.0, ["b"])
