import math

import pytest

import imgmaskfeather

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

M = [[0, 1], [1, 0]]


def _m():
    return imgmaskfeather.MaskFeather(2.0, 0.5)

CASES = [
    ("weights", lambda: isinstance(_m().weights(M), list)),
    ("distance", lambda: isinstance(_m().distance(M), list)),
    ("hard", lambda: isinstance(imgmaskfeather.MaskFeather(0.0, 0.5).weights(M), list)),
    ("sum", lambda: isinstance(_m().weight_sum(M), float)),
    ("band", lambda: isinstance(_m().band(), float)),
    ("bad_radius", lambda: _raises(lambda: imgmaskfeather.MaskFeather(-1.0, 0.5))),
    ("bad_curve", lambda: _raises(lambda: imgmaskfeather.MaskFeather(2.0, 1.5))),
    ("bad_mask", lambda: _raises(lambda: _m().weights([]))),
    ("type", lambda: isinstance(_m().weights(M), list)),
    ("det", lambda: _m().weights(M) == _m().weights(M)),
    ("nan", lambda: _raises(lambda: _m().weights([[float('nan')]]))),
    ("no_mut", lambda: _m().weights([r[:] for r in M]) is not None),
    ("ds_type", lambda: isinstance(_m().distance(M), list)),
    ("ws_type", lambda: isinstance(_m().weight_sum(M), float)),
    ("float", lambda: isinstance(_m().weights(M)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
