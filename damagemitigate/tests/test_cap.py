"""总减伤钳制到上限，且永远达不到 100%。"""

import pytest

from damagemitigate import DamageMitigate


def test_cap_clamps_additive_overflow():
    dm = DamageMitigate(0.9)
    dm.add(0.9, "add", source="a", group="g1")
    dm.add(0.8, "add", source="b", group="g2")  # 原始和 1.7，远超 cap
    assert dm.total() == pytest.approx(0.9)
    assert dm.apply(100.0) == pytest.approx(10.0)


def test_cap_clamps_multiplicative_overflow():
    dm = DamageMitigate(0.8)
    for i in range(10):
        dm.add(0.9, "mul", source=f"s{i}", group=f"g{i}")
    # 原始乘法减伤趋近 1，但必须被钳到 0.8
    assert dm.total() == pytest.approx(0.8)
    assert dm.apply(100.0) == pytest.approx(20.0)


def test_mitigation_never_reaches_full():
    dm = DamageMitigate(0.999999)
    for i in range(50):
        dm.add(0.99, "mul", source=f"s{i}", group=f"g{i}")
    assert dm.total() < 1.0
    assert dm.multiplier() > 0.0
    assert dm.apply(1.0) > 0.0


def test_values_below_cap_are_not_clamped():
    dm = DamageMitigate(0.9)
    dm.add(0.3, "add", source="a", group="g1")
    dm.add(0.2, "add", source="b", group="g2")
    assert dm.total() == pytest.approx(0.5)


def test_cap_applies_per_channel_independently():
    dm = DamageMitigate(0.7)
    dm.add(0.95, "add", channel="physical", source="a")
    dm.add(0.5, "add", channel="elemental", source="b")
    assert dm.total("physical") == pytest.approx(0.7)
    assert dm.total("elemental") == pytest.approx(0.5)


def test_zero_damage_stays_zero_but_positive_damage_never_zero():
    dm = DamageMitigate(0.9)
    for i in range(20):
        dm.add(0.99, "add", source=f"s{i}", group=f"g{i}")
    assert dm.apply(0.0) == 0.0
    assert dm.apply(1e-12) > 0.0
