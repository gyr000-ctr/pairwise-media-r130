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
    ("stamina", lambda: (_g().block(0.0, 10.0), _g().stamina() < 100.0)[1]),
    ("poise", lambda: (_g().block(0.0, 10.0), _g().poise() > 0.0)[1]),
    ("angle", lambda: (_g().block(3.14, 10.0), _g().stamina() == 100.0)[1]),
    ("break", lambda: (_g().block(0.0, 1000.0), _g().broken())[1] is True),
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
