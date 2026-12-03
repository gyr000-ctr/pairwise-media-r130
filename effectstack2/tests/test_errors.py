"""非法效果与非法互斥组必须抛出可区分的异常类型。

两类异常都继承 ValueError（基线 ``_raises`` 默认捕获 ValueError），
但彼此独立、可分别 ``pytest.raises`` 捕获；并提供常用别名导出。
"""

import pytest

import effectstack2
from effectstack2 import (
    BadGroupError,
    BadEffectError,
    EffectStack2,
    EffectStackError,
    GroupError,
    IllegalGroupError,
    IllegalEffectError,
    InvalidEffectError,
    InvalidGroupError,
)


def test_exception_hierarchy_is_distinguishable():
    assert issubclass(InvalidEffectError, EffectStackError)
    assert issubclass(InvalidGroupError, EffectStackError)
    assert issubclass(InvalidEffectError, ValueError)
    assert issubclass(InvalidGroupError, ValueError)
    # 两类错误互不为对方子类
    assert not issubclass(InvalidEffectError, InvalidGroupError)
    assert not issubclass(InvalidGroupError, InvalidEffectError)
    # 别名指向同一类型
    assert effectstack2.EffectError is InvalidEffectError
    assert effectstack2.GroupError is InvalidGroupError
    assert IllegalEffectError is InvalidEffectError
    assert IllegalGroupError is InvalidGroupError
    assert BadEffectError is InvalidEffectError
    assert BadGroupError is InvalidGroupError


@pytest.mark.parametrize("bad_prio", [
    -1, -0.01, float("-inf"), float("nan"), "1", None, True, False,
])
def test_invalid_priority_raises_invalid_effect(bad_prio):
    es = EffectStack2()
    with pytest.raises(InvalidEffectError):
        es.push("a", bad_prio, "g", 1.0)
    # 同时满足基线测试以 ValueError 统一捕获的约定
    with pytest.raises(ValueError):
        EffectStack2().push("a", bad_prio, "g", 1.0)


@pytest.mark.parametrize("bad_group", [
    "", None, 1, 1.5, True, False, ["g"], object(),
])
def test_invalid_group_raises_invalid_group(bad_group):
    with pytest.raises(InvalidGroupError):
        EffectStack2().push("a", 1, bad_group, 1.0)
    with pytest.raises(ValueError):
        EffectStack2().push("a", 1, bad_group, 1.0)


@pytest.mark.parametrize("bad_value", [
    float("nan"), float("inf"), float("-inf"), "1.0", None, True, False,
])
def test_invalid_value_raises_invalid_effect(bad_value):
    with pytest.raises(InvalidEffectError):
        EffectStack2().push("a", 1, "g", bad_value)


@pytest.mark.parametrize("bad_name", ["", None, 1, 1.5, [], ["a"], True])
def test_invalid_name_raises_invalid_effect(bad_name):
    with pytest.raises(InvalidEffectError):
        EffectStack2().push(bad_name, 1, "g", 1.0)


def test_error_messages_identify_the_problem():
    es = EffectStack2()
    with pytest.raises(InvalidGroupError) as exc_info:
        es.push("a", 1, "", 1.0)
    assert "group" in str(exc_info.value)
    assert type(exc_info.value).__name__ == "InvalidGroupError"

    with pytest.raises(InvalidEffectError) as exc_info:
        es.push("a", -1, "g", 1.0)
    assert "prio" in str(exc_info.value)
    assert type(exc_info.value).__name__ == "InvalidEffectError"

    with pytest.raises(InvalidEffectError) as exc_info:
        es.push("a", 1, "g", float("nan"))
    assert "value" in str(exc_info.value)


def test_valid_boundary_inputs_accepted():
    es = EffectStack2()
    assert es.push("zero-prio", 0, "g0", 0.0) is True
    assert es.push("int-value", 3, "g1", 2) is True
    assert es.push("negative-value", 1, "g2", -4.5) is True
    assert es.total() == pytest.approx(0.0 + 2.0 - 4.5)


def test_failed_push_does_not_mutate_stack():
    es = EffectStack2()
    es.push("ok", 1, "g", 1.0)
    with pytest.raises(InvalidGroupError):
        es.push("bad", 2, "", 9.0)
    with pytest.raises(InvalidEffectError):
        es.push("bad2", -1, "g", 9.0)
    assert es.active_names() == ["ok"]
    assert len(es) == 1
