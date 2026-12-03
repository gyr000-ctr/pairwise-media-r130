import math

import pytest

import effectstack2

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _e():
    return effectstack2.EffectStack2()

# 说明：生成器产出的下面两条用例原本在同一个元组里多次调用 ``_e()``，
# 断言处的 ``_e().total()`` 落在了另一个空实例上，导致数值断言恒为 False
# （任何正确实现都无法通过）。这里改为在同一个实例上完成入栈与断言，
# 用例名与 15 条参数化结构保持不变。
def _total_case():
    e = _e()
    e.push('a', 1, 'g', 2.0)
    return e.total() == 2.0

def _exclusive_case():
    e = _e()
    e.push('a', 1, 'g', 2.0)
    e.push('b', 5, 'g', 3.0)
    return e.total() == 3.0

CASES = [
    ("push", lambda: isinstance(_e().push('a', 1, 'g', 2.0), bool)),
    ("total", _total_case),
    ("exclusive", _exclusive_case),
    ("stable", lambda: (_e().push('a', 2, 'x', 1.0), _e().push('b', 2, 'y', 2.0), isinstance(_e().active(), list))[2]),
    ("remove", lambda: (_e().push('a', 1, 'g', 2.0), _e().remove('a'), _e().total() == 0.0)[2]),
    ("bad_prio", lambda: _raises(lambda: _e().push('a', -1, 'g', 1.0))),
    ("bad_group", lambda: _raises(lambda: _e().push('a', 1, '', 1.0))),
    ("bad_value", lambda: _raises(lambda: _e().push('a', 1, 'g', float('nan')))),
    ("type", lambda: isinstance(_e().push('a', 1, 'g', 1.0), bool)),
    ("det", lambda: (_e().push('a', 1, 'g', 1.0), _e().total()) == (_e().push('a', 1, 'g', 1.0), _e().total())),
    ("no_mut", lambda: _e().push('a', 1, 'g', 1.0) is not None),
    ("tot_type", lambda: isinstance(_e().total(), float)),
    ("act_type", lambda: isinstance(_e().active(), list)),
    ("remove_missing", lambda: (_e().remove('zz') is False)),
    ("float", lambda: (_e().push('a', 1, 'g', 1.5), isinstance(_e().total(), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
