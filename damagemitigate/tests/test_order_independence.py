"""加法 / 乘法混合结算，以及与顺序无关性（≤1e-9）。"""

import itertools

import pytest

from damagemitigate import DamageMitigate


def _build(order):
    """按给定顺序注册同一组规则，返回结算结果。"""
    dm = DamageMitigate(0.99)
    for value, kind, source, group in order:
        dm.add(value, kind, source=source, group=group)
    return dm.apply(100.0), dm.total()


RULES = [
    (0.2, "add", "s1", "g1"),
    (0.15, "add", "s2", "g2"),
    (0.5, "mul", "s3", "g3"),
    (0.25, "mul", "s4", "g4"),
    (0.1, "add", "s5", "g5"),
]


def test_add_then_mul_formula():
    dm = DamageMitigate(0.99)
    dm.add(0.5, "add", source="a", group="g1")
    dm.add(0.5, "mul", source="b", group="g2")
    # add 和 = 0.5，mul 因子积 = 0.5
    # 总减伤 = 0.5 + 0.5 * 0.5 = 0.75，剩余 25
    assert dm.apply(100.0) == pytest.approx(25.0)
    assert dm.total() == pytest.approx(0.75)


def test_pure_additive_is_sum():
    dm = DamageMitigate(0.99)
    dm.add(0.1, "add", source="a", group="g1")
    dm.add(0.2, "add", source="b", group="g2")
    dm.add(0.3, "add", source="c", group="g3")
    assert dm.total() == pytest.approx(0.6)
    assert dm.apply(200.0) == pytest.approx(80.0)


def test_pure_multiplicative_is_product():
    dm = DamageMitigate(0.99)
    dm.add(0.5, "mul", source="a", group="g1")  # 因子 0.5
    dm.add(0.5, "mul", source="b", group="g2")  # 因子 0.5
    assert dm.apply(100.0) == pytest.approx(25.0)


def test_order_independence_all_permutations():
    results = set()
    for perm in itertools.permutations(RULES):
        applied, total = _build(perm)
        results.add((round(applied, 12), round(total, 12)))
    assert len(results) == 1
    applied, total = next(iter(results))
    # 手工核算：add 和 = 0.45，mul 因子积 = 0.5*0.75 = 0.375
    # 总减伤 = 0.45 + 0.55 * (1 - 0.375) = 0.45 + 0.34375 = 0.79375
    assert total == pytest.approx(0.79375, abs=1e-9)
    assert applied == pytest.approx(20.625, abs=1e-9)


def test_pairwise_order_difference_within_tolerance():
    # 两种极端插入顺序，逐对比较，差值必须 ≤ 1e-9
    forward = _build(RULES)
    reverse = _build(list(reversed(RULES)))
    for a, b in zip(forward, reverse):
        assert abs(a - b) <= 1e-9


def test_many_rules_order_independence_with_tolerance():
    base = [
        ((i * 37) % 91 / 100.0, "add" if i % 2 == 0 else "mul", f"s{i}", f"g{i}")
        for i in range(40)
    ]
    r1 = _build(base)
    r2 = _build(list(reversed(base)))
    r3 = _build(base[::3] + base[:3] + base[1::3] + base[2::3])
    for a, b in zip(r1, r2):
        assert abs(a - b) <= 1e-9
    for a, c in zip(r1, r3):
        assert abs(a - c) <= 1e-9


def test_deterministic_repeated_construction():
    def run():
        dm = DamageMitigate(0.9)
        dm.add(0.1, "add", source="a", group="g1")
        dm.add(0.3, "mul", source="b", group="g2")
        return dm.apply(100.0)

    assert run() == run()
