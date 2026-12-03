"""分通道：物理 / 元素各自独立维护规则。"""

import pytest

from damagemitigate import Channel, DamageMitigate


def test_channels_are_independent():
    dm = DamageMitigate(0.9)
    dm.add(0.5, "add", channel="physical", source="a")
    assert dm.apply(100.0, channel="physical") == pytest.approx(50.0)
    # 元素通道没有任何规则，全额伤害
    assert dm.apply(100.0, channel="elemental") == pytest.approx(100.0)


def test_channel_enum_and_string_equivalent():
    dm1 = DamageMitigate(0.9)
    dm2 = DamageMitigate(0.9)
    dm1.add(0.3, "add", channel=Channel.PHYSICAL, source="a")
    dm2.add(0.3, "add", channel="physical", source="a")
    assert dm1.apply(80.0, channel=Channel.PHYSICAL) == pytest.approx(
        dm2.apply(80.0, channel="physical")
    )


def test_each_channel_has_own_mutex_groups():
    dm = DamageMitigate(0.9)
    # 同 source 同 group，但在不同通道，互不影响
    assert dm.add(0.2, "add", channel="physical", source="s1", group="g1") is True
    assert dm.add(0.4, "add", channel="elemental", source="s1", group="g1") is True
    assert dm.total("physical") == pytest.approx(0.2)
    assert dm.total("elemental") == pytest.approx(0.4)


def test_rules_listing_only_returns_active_channel_rules():
    dm = DamageMitigate(0.9)
    dm.add(0.2, "add", channel="physical", source="a")
    dm.add(0.3, "mul", channel="elemental", source="b")
    assert len(dm.rules("physical")) == 1
    assert len(dm.rules("elemental")) == 1


def test_remove_scoped_to_channel():
    dm = DamageMitigate(0.9)
    dm.add(0.2, "add", channel="physical", source="a", group="g")
    dm.add(0.2, "add", channel="elemental", source="a", group="g")
    assert dm.remove("a", "g", channel="physical") is True
    assert dm.total("physical") == pytest.approx(0.0)
    assert dm.total("elemental") == pytest.approx(0.2)
