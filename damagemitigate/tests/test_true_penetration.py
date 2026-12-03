"""真实伤害穿透全部减伤。"""

import pytest

from damagemitigate import Channel, DamageMitigate, InvalidChannelError


@pytest.fixture
def stacked():
    dm = DamageMitigate(0.9)
    dm.add(0.8, "add", channel="physical", source="a")
    dm.add(0.9, "mul", channel="physical", source="b", group="g2")
    dm.add(0.8, "add", channel="elemental", source="c")
    return dm


def test_true_damage_passes_through(stacked):
    # 物理/元素都被大幅削减，真实伤害分毫不减
    assert stacked.apply(123.456, channel="true") == 123.456
    assert stacked.apply(123.456, channel=Channel.TRUE) == 123.456


def test_true_channel_total_is_zero(stacked):
    assert stacked.total("true") == 0.0
    assert stacked.multiplier("true") == 1.0


def test_true_channel_accepts_no_rules(stacked):
    with pytest.raises(InvalidChannelError):
        stacked.add(0.1, "add", channel="true", source="x")
    with pytest.raises(InvalidChannelError):
        stacked.add(0.1, "mul", channel=Channel.TRUE, source="x")


def test_true_channel_has_no_listed_rules(stacked):
    assert stacked.rules("true") == []


def test_true_damage_even_when_cap_would_clamp_others():
    dm = DamageMitigate(0.5)
    dm.add(0.95, "add", channel="physical", source="a")
    assert dm.apply(100.0, "physical") == pytest.approx(50.0)  # 被 cap 钳制
    assert dm.apply(100.0, "true") == pytest.approx(100.0)  # 真实穿透
