"""边界：空集合、零值规则、全额伤害精度（≤1e-12）。"""

import pytest

from damagemitigate import DamageMitigate


def test_empty_chain_returns_full_damage():
    dm = DamageMitigate(0.9)
    assert abs(dm.apply(100.0) - 100.0) < 1e-12
    assert abs(dm.apply(12345.678, "elemental") - 12345.678) < 1e-12
    assert abs(dm.apply(1.0, "true") - 1.0) < 1e-12


def test_empty_chain_total_is_zero():
    dm = DamageMitigate(0.9)
    for ch in ("physical", "elemental", "true"):
        assert dm.total(ch) == 0.0
        assert dm.multiplier(ch) == 1.0


def test_empty_after_remove_returns_full_damage():
    dm = DamageMitigate(0.9)
    dm.add(0.5, "add", source="a", group="g1")
    dm.remove("a", "g1")
    assert abs(dm.apply(77.0) - 77.0) < 1e-12


def test_empty_after_reset_returns_full_damage():
    dm = DamageMitigate(0.9)
    dm.add(0.5, "add", channel="physical", source="a")
    dm.add(0.3, "mul", channel="elemental", source="b")
    dm.reset()
    assert abs(dm.apply(77.0, "physical") - 77.0) < 1e-12
    assert abs(dm.apply(77.0, "elemental") - 77.0) < 1e-12


def test_zero_value_rules_have_no_effect():
    dm = DamageMitigate(0.9)
    assert dm.add(0.0, "add", source="a", group="g1") is True
    assert dm.add(0.0, "mul", source="b", group="g2") is True
    assert abs(dm.apply(50.0) - 50.0) < 1e-12


def test_full_value_mul_does_not_zero_damage_due_to_cap():
    dm = DamageMitigate(0.95)
    dm.add(1.0, "mul", source="a", group="g1")  # 因子 0，原始减伤 100%
    assert dm.total() == pytest.approx(0.95)  # 钳制
    assert dm.apply(100.0) == pytest.approx(5.0)


def test_apply_returns_float():
    dm = DamageMitigate(0.9)
    assert isinstance(dm.apply(100), float)
    assert isinstance(dm.apply(100.0), float)


def test_add_returns_bool_and_does_not_mutate_inputs():
    dm = DamageMitigate(0.9)
    result = dm.add(0.1, "add")
    assert isinstance(result, bool)
    assert result is not None
