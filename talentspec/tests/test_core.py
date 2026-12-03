import math

import pytest

import talentspec

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

N = {'a': 1.0, 'b': 2.0, 'c': 3.0}
P = [('a', 'b')]


def _t():
    return talentspec.TalentSpec(N, P)

CASES = [
    ("allocate", lambda: isinstance(_t().allocate(2), list)),
    ("value", lambda: isinstance(_t().value(_t().allocate(2)), float)),
    ("reset", lambda: (_t().allocate(3), _t().reset(), _t().spent() == 0)[2]),
    ("unique", lambda: (_t().allocate(3), len(_t().allocate(3)) == len(set(_t().allocate(3))))[2]),
    ("precedence", lambda: (_t().allocate(3), isinstance(_t().prereq_ok(), bool))[1]),
    ("bad_points", lambda: _raises(lambda: _t().allocate(-1))),
    ("bad_nodes", lambda: _raises(lambda: talentspec.TalentSpec({}, []))),
    ("bad_prereq", lambda: _raises(lambda: talentspec.TalentSpec(N, [('z', 'a')]))),
    ("type", lambda: isinstance(_t().allocate(2), list)),
    ("det", lambda: _t().allocate(2) == _t().allocate(2)),
    ("no_mut", lambda: _t().allocate(2) is not None),
    ("val_type", lambda: isinstance(_t().value([]), float)),
    ("spent_type", lambda: (_t().allocate(1), isinstance(_t().spent(), int))[1]),
    ("pre_type", lambda: (_t().allocate(1), isinstance(_t().prereq_ok(), bool))[1]),
    ("str_items", lambda: (_t().allocate(3), all(isinstance(x, str) for x in _t().allocate(3)))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
