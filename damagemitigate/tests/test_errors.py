"""非法通道与非法上限必须是可区分的不同异常。"""

import pytest

from damagemitigate import (
    DamageMitigate,
    InvalidCapError,
    InvalidChannelError,
    InvalidRuleError,
    MitigationError,
)


def test_invalid_channel_string_is_distinct_from_invalid_cap():
    dm = DamageMitigate(0.9)
    with pytest.raises(InvalidChannelError):
        dm.apply(100.0, channel="poison")
    with pytest.raises(InvalidChannelError):
        dm.add(0.1, "add", channel="poison", source="a")


def test_invalid_channel_type():
    dm = DamageMitigate(0.9)
    with pytest.raises(InvalidChannelError):
        dm.apply(100.0, channel=42)
    with pytest.raises(InvalidChannelError):
        dm.total(None)


def test_invalid_cap_values():
    for bad in (1.0, 0.0, -0.1, 1.5, float("nan"), float("inf")):
        with pytest.raises(InvalidCapError):
            DamageMitigate(bad)


def test_invalid_cap_type():
    with pytest.raises(InvalidCapError):
        DamageMitigate("0.9")
    with pytest.raises(InvalidCapError):
        DamageMitigate(True)


def test_channel_and_cap_errors_are_distinguishable():
    # 两类错误都能被 MitigationError 捕获，但彼此互不属于对方
    assert issubclass(InvalidChannelError, MitigationError)
    assert issubclass(InvalidCapError, MitigationError)
    assert not issubclass(InvalidChannelError, InvalidCapError)
    assert not issubclass(InvalidCapError, InvalidChannelError)

    dm = DamageMitigate(0.9)
    # 同一调用点不会把通道错误和上限错误混为一谈
    for fn, expected in (
        (lambda: DamageMitigate(1.0), InvalidCapError),
        (lambda: dm.apply(1.0, "nope"), InvalidChannelError),
    ):
        with pytest.raises(expected):
            fn()


def test_bad_kind_raises_rule_error():
    dm = DamageMitigate(0.9)
    with pytest.raises(InvalidRuleError):
        dm.add(0.2, "bogus", source="a")


def test_bad_value_raises_rule_error():
    dm = DamageMitigate(0.9)
    for bad in (-0.2, 1.1, float("nan"), float("inf"), "0.2", None, True):
        with pytest.raises(InvalidRuleError):
            dm.add(bad, "add", source="a")


def test_bad_source_and_group():
    dm = DamageMitigate(0.9)
    with pytest.raises(InvalidRuleError):
        dm.add(0.2, "add", source="", group="g1")
    with pytest.raises(InvalidRuleError):
        dm.add(0.2, "add", source="a", group="")
    with pytest.raises(InvalidRuleError):
        dm.add(0.2, "add", source=None)  # type: ignore[arg-type]


def test_bad_damage_input():
    dm = DamageMitigate(0.9)
    with pytest.raises(InvalidRuleError):
        dm.apply(float("nan"))
    with pytest.raises(InvalidRuleError):
        dm.apply("100")
