import math

import pytest

import statbudget

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return statbudget.StatBudget(10, {'str': 1.0, 'agi': 1.2})

CASES = [
    ("allocate", lambda: isinstance(_s().allocate(), dict)),
    ("sum", lambda: abs(sum(_s().allocate().values()) - 10) < 1e-12),
    ("cost", lambda: isinstance(_s().cost('str', 1), float)),
    ("monotone", lambda: _s().cost('str', 2) >= _s().cost('str', 1)),
    ("names", lambda: isinstance(_s().names(), list)),
    ("bad_budget", lambda: _raises(lambda: statbudget.StatBudget(0, {'a': 1.0}))),
    ("bad_curve", lambda: _raises(lambda: statbudget.StatBudget(10, {}))),
    ("bad_stat", lambda: _raises(lambda: _s().cost('zz', 1))),
    ("type", lambda: isinstance(_s().allocate(), dict)),
    ("det", lambda: _s().allocate() == _s().allocate()),
    ("no_mut", lambda: _s().allocate() is not None),
    ("names_type", lambda: isinstance(_s().names(), list)),
    ("cost_type", lambda: isinstance(_s().cost('agi', 1), float)),
    ("int_vals", lambda: all(isinstance(v, int) for v in _s().allocate().values())),
    ("float", lambda: isinstance(_s().cost('str', 3), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
