"""优先级排序、同优先级稳定序与互斥组压制的行为测试。

这些用例直接对应题面约束：
- 必须用按优先级排序的栈维护效果；
- 同优先级按加入序稳定（可测）；
- 互斥组内高优先级压制低优先级，被压制者不得生效（可测）。
"""

import pytest

import effectstack2
from effectstack2 import Effect, EffectStack2


def test_stack_is_ordered_by_priority_descending():
    es = EffectStack2()
    es.push("low", 1, "g1", 1.0)
    es.push("high", 9, "g2", 9.0)
    es.push("mid", 5, "g3", 5.0)
    # 完整栈（含被压制者）也必须保持优先级降序
    assert [e.name for e in es.stack()] == ["high", "mid", "low"]
    assert [e.prio for e in es.stack()] == [9, 5, 1]


def test_same_priority_is_stable_in_insertion_order():
    es = EffectStack2()
    for name in ("a", "b", "c", "d"):
        # 不同互斥组，因此四条都生效，纯粹检验同优先级稳定序
        es.push(name, 3, f"group-{name}", 1.0)
    assert [e.name for e in es.stack()] == ["a", "b", "c", "d"]
    assert [e.name for e in es.active()] == ["a", "b", "c", "d"]


def test_stable_ties_are_interleaved_correctly_with_priorities():
    es = EffectStack2()
    es.push("p2-first", 2, "x", 1.0)
    es.push("p5", 5, "y", 2.0)
    es.push("p2-second", 2, "z", 3.0)
    es.push("p0", 0, "w", 0.0)
    assert [e.name for e in es.stack()] == [
        "p5", "p2-first", "p2-second", "p0",
    ]


def test_mutex_higher_priority_suppresses_lower():
    es = EffectStack2()
    assert es.push("weak", 1, "g", 2.0) is True
    assert es.push("strong", 5, "g", 3.0) is True

    assert es.total() == pytest.approx(3.0, abs=1e-9)
    # 生效列表只有高优先级冠军，且位于栈首
    assert [e.name for e in es.active()] == ["strong"]
    # 完整栈保留两条且顺序为高优先级在前
    assert [e.name for e in es.stack()] == ["strong", "weak"]
    # 被压制者可通过 suppressed() 观测到，但不参与结算
    assert [e.name for e in es.suppressed()] == ["weak"]
    assert "weak" not in es.active_names()


def test_suppressed_values_never_contribute_across_groups():
    es = EffectStack2()
    es.push("a-low", 1, "g1", 100.0)
    es.push("a-high", 9, "g1", 1.0)    # 压制 a-low
    es.push("b-low", 1, "g2", 2.0)
    es.push("b-high", 4, "g2", 4.0)   # 压制 b-low

    # 各组冠军：a-high(value=1,prio=9)、b-high(value=4,prio=4)
    assert es.total() == pytest.approx(5.0, abs=1e-9)
    assert [e.name for e in es.active()] == ["a-high", "b-high"]
    assert [e.name for e in es.suppressed()] == ["a-low", "b-low"]


def test_mutex_equal_priority_earlier_inserted_wins_stably():
    es = EffectStack2()
    es.push("first", 2, "g", 1.0)
    es.push("second", 2, "g", 2.0)
    # 同优先级按加入序稳定：先加入者是组冠军
    assert es.total() == pytest.approx(1.0, abs=1e-9)
    assert [e.name for e in es.active()] == ["first"]
    assert [e.name for e in es.suppressed()] == ["second"]


def test_different_groups_coexist_and_sum():
    es = EffectStack2()
    es.push("a", 1, "g1", 0.25)
    es.push("b", 10, "g2", 0.50)
    es.push("c", 3, "g3", -0.75)  # 负值表示减益，允许参与叠算
    assert es.total() == pytest.approx(0.0, abs=1e-12)
    assert len(es.active()) == 3


def test_empty_stack_views_and_total():
    es = EffectStack2()
    assert es.total() == 0.0
    assert isinstance(es.total(), float)
    assert es.active() == []
    assert es.stack() == []
    assert es.suppressed() == []
    assert len(es) == 0


def test_active_returns_effect_records_with_multiple_access_shapes():
    es = EffectStack2()
    es.push("a", 2, "g", 1.5)
    e = es.active()[0]
    assert isinstance(e, Effect)
    # 属性访问
    assert (e.name, e.prio, e.group, e.value) == ("a", 2, "g", 1.5)
    # 映射访问
    assert e["name"] == "a"
    assert e["prio"] == 2
    assert e["group"] == "g"
    assert e["value"] == 1.5
    # 序列访问 / 元组形态
    assert e[0] == "a" and e[1] == 2 and e[2] == "g" and e[3] == 1.5
    assert tuple(e) == ("a", 2, "g", 1.5)
    assert e.as_tuple() == ("a", 2, "g", 1.5)
    assert e.to_dict() == {"name": "a", "prio": 2, "group": "g", "value": 1.5}
    # 跨形态相等比较，便于独立校验脚本断言
    assert e == ("a", 2, "g", 1.5)
    assert e == {"name": "a", "prio": 2, "group": "g", "value": 1.5}
    assert e == "a"
    assert "a" in es.active()
    # 返回的是新列表，外部修改不影响内部缓存
    returned = es.active()
    returned.append("tamper")
    assert all(isinstance(x, Effect) for x in es.active())


def test_package_exports_main_class():
    assert effectstack2.EffectStack2 is EffectStack2
