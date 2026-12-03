"""来源互斥：同一 (source, group) 只取最强一条。"""

import pytest

from damagemitigate import DamageMitigate


def test_same_source_group_keeps_strongest_add():
    dm = DamageMitigate(0.9)
    assert dm.add(0.2, "add", source="s1", group="g1") is True
    assert dm.add(0.5, "add", source="s1", group="g1") is True  # 更强，替换
    assert dm.add(0.3, "add", source="s1", group="g1") is False  # 更弱，拒绝
    assert len(dm.rules()) == 1
    assert dm.total() == pytest.approx(0.5)


def test_same_source_different_groups_coexist():
    dm = DamageMitigate(0.9)
    dm.add(0.2, "add", source="s1", group="g1")
    dm.add(0.3, "add", source="s1", group="g2")
    assert len(dm.rules()) == 2
    assert dm.total() == pytest.approx(0.5)


def test_different_sources_never_conflict():
    dm = DamageMitigate(0.9)
    dm.add(0.4, "add", source="s1", group="g1")
    dm.add(0.4, "add", source="s2", group="g1")
    assert len(dm.rules()) == 2
    assert dm.total() == pytest.approx(0.8)


def test_mul_rules_same_group_keep_strongest():
    dm = DamageMitigate(0.9)
    dm.add(0.2, "mul", source="s1", group="g1")
    dm.add(0.6, "mul", source="s1", group="g1")  # 更强，替换
    assert len(dm.rules()) == 1
    # 仅剩 0.6 的乘法减伤：保留因子 0.4
    assert dm.apply(100.0) == pytest.approx(40.0)


def test_mixed_kind_in_same_group_compares_by_reduction_value():
    dm = DamageMitigate(0.95)
    dm.add(0.5, "add", source="s1", group="g1")
    # 同组的 mul 减伤比例 0.3 比 0.5 弱，应被拒绝
    assert dm.add(0.3, "mul", source="s1", group="g1") is False
    assert len(dm.rules()) == 1
    assert dm.rules()[0].kind == "add"
    # 更强的 mul（0.7）替换
    assert dm.add(0.7, "mul", source="s1", group="g1") is True
    assert dm.rules()[0].kind == "mul"


def test_equal_strength_first_rule_wins():
    dm = DamageMitigate(0.9)
    assert dm.add(0.4, "add", source="s1", group="g1") is True
    assert dm.add(0.4, "add", source="s1", group="g1") is False
    assert len(dm.rules()) == 1


def test_remove_then_readd_works():
    dm = DamageMitigate(0.9)
    dm.add(0.5, "add", source="s1", group="g1")
    assert dm.remove("s1", "g1") is True
    assert dm.total() == pytest.approx(0.0)
    assert dm.remove("s1", "g1") is False
    dm.add(0.3, "add", source="s1", group="g1")
    assert dm.total() == pytest.approx(0.3)


def test_default_group_collapses_unnamed_rules_from_same_source():
    dm = DamageMitigate(0.9)
    dm.add(0.1, "add", source="s1")
    dm.add(0.4, "add", source="s1")  # 同 source 默认 group，互斥
    assert dm.total() == pytest.approx(0.4)
