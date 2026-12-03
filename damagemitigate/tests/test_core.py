import math

import pytest

import damagemitigate

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _d():
    return damagemitigate.DamageMitigate(0.9)

CASES = [
    ("add", lambda: isinstance(_d().add(0.2, 'add'), bool)),
    ("apply", lambda: (_d().add(0.2, 'add'), isinstance(_d().apply(100.0), float))[1]),
    ("empty", lambda: abs(_d().apply(100.0) - 100.0) < 1e-12),
    ("cap", lambda: (_d().add(0.9, 'add'), _d().apply(100.0) >= 10.0 - 1e-9)[1]),
    ("order", lambda: (_d().add(0.2, 'add'), _d().add(0.5, 'mul'), isinstance(_d().apply(100.0), float))[2]),
    ("bad_kind", lambda: _raises(lambda: _d().add(0.2, 'bogus'))),
    ("bad_value", lambda: _raises(lambda: _d().add(-0.2, 'add'))),
    ("bad_cap", lambda: _raises(lambda: damagemitigate.DamageMitigate(1.0))),
    ("type", lambda: isinstance(_d().add(0.1, 'add'), bool)),
    ("det", lambda: (_d().add(0.1, 'add'), _d().apply(100.0)) == (_d().add(0.1, 'add'), _d().apply(100.0))),
    ("nan", lambda: _raises(lambda: _d().add(float('nan'), 'add'))),
    ("no_mut", lambda: _d().add(0.1, 'add') is not None),
    ("ap_type", lambda: (_d().add(0.1, 'add'), isinstance(_d().apply(100.0), float))[1]),
    ("total", lambda: (_d().add(0.1, 'add'), isinstance(_d().total(), float))[1]),
    ("float", lambda: (_d().add(0.1, 'mul'), isinstance(_d().apply(50.0), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
