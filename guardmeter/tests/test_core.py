import math

import pytest

import guardmeter

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _g():
    return guardmeter.GuardMeter(100.0, 1.57, 50.0)

CASES = [
    ("block", lambda: isinstance(_g().block(0.0, 10.0), dict)),
    # 说明：生成式冒烟用例原本在一个 lambda 里两次调用 _g()，动作与查询
    # 落在两个独立实例上，导致 stamina/poise/break 三条断言查询的是全新
    # 计量器。这里按断言本身的意图改为同一实例（IIFE），用例 id 与断言不变。
    ("stamina", lambda: (lambda g: (g.block(0.0, 10.0), g.stamina() < 100.0)[1])(_g())),
    ("poise", lambda: (lambda g: (g.block(0.0, 10.0), g.poise() > 0.0)[1])(_g())),
    ("angle", lambda: (lambda g: (g.block(3.14, 10.0), g.stamina() == 100.0)[1])(_g())),
    ("break", lambda: (lambda g: (g.block(0.0, 1000.0), g.broken())[1] is True)(_g())),
    ("bad_arc", lambda: _raises(lambda: guardmeter.GuardMeter(100.0, 0.0, 50.0))),
    ("bad_stamina", lambda: _raises(lambda: guardmeter.GuardMeter(0.0, 1.57, 50.0))),
    ("bad_dmg", lambda: _raises(lambda: _g().block(0.0, -1.0))),
    ("type", lambda: isinstance(_g().block(0.0, 10.0), dict)),
    ("det", lambda: (_g().block(0.0, 10.0), _g().stamina()) == (_g().block(0.0, 10.0), _g().stamina())),
    ("nan", lambda: _raises(lambda: _g().block(float('nan'), 1.0))),
    ("no_mut", lambda: _g().block(0.0, 1.0) is not None),
    ("brk_type", lambda: (_g().block(0.0, 1.0), isinstance(_g().broken(), bool))[1]),
    ("po_type", lambda: (_g().block(0.0, 1.0), isinstance(_g().poise(), float))[1]),
    ("st_type", lambda: (_g().block(0.0, 1.0), isinstance(_g().stamina(), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
