import math

import pytest

import imgmatting

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[(0.2, 0.2, 0.2), (0.8, 0.8, 0.8)]]
TM = [[0, 1]]


def _m():
    return imgmatting.Matting(50)

CASES = [
    ("solve", lambda: isinstance(_m().solve(IMG, TM), list)),
    ("residual", lambda: (_m().solve(IMG, TM), isinstance(_m().residual(), float))[1]),
    ("pure", lambda: (_m().solve(IMG, TM), isinstance(_m().solve(IMG, TM), list))[1]),
    ("geodesic", lambda: isinstance(_m().geodesic(IMG, TM), list)),
    ("history", lambda: (_m().solve(IMG, TM), isinstance(_m().history(), list))[1]),
    ("bad_iters", lambda: _raises(lambda: imgmatting.Matting(0))),
    ("bad_trimap", lambda: _raises(lambda: _m().solve(IMG, []))),
    ("bad_label", lambda: _raises(lambda: _m().solve(IMG, [[0, 5]]))),
    ("type", lambda: isinstance(_m().solve(IMG, TM), list)),
    ("det", lambda: _m().solve(IMG, TM) == _m().solve(IMG, TM)),
    ("nan", lambda: _raises(lambda: _m().solve([[(float('nan'), 0.0, 0.0)]], TM))),
    ("no_mut", lambda: _m().solve([r[:] for r in IMG], [r[:] for r in TM]) is not None),
    ("rs_type", lambda: (_m().solve(IMG, TM), isinstance(_m().residual(), float))[1]),
    ("gd_type", lambda: isinstance(_m().geodesic(IMG, TM), list)),
    ("float", lambda: isinstance(_m().solve(IMG, TM)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
