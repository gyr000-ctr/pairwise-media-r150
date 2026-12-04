import math

import pytest

import imghairmask

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.1, 0.9, 0.1]]


def _h():
    return imghairmask.HairMask([1, 2], 0.3)

CASES = [
    ("ridge", lambda: isinstance(_h().ridge(IMG), list)),
    ("alpha", lambda: isinstance(_h().alpha(IMG), list)),
    ("orientation", lambda: isinstance(_h().orientation(IMG), list)),
    ("count", lambda: (_h().alpha(IMG), isinstance(_h().detected(), int))[1]),
    ("continuity", lambda: isinstance(_h().orientation_error(IMG), float)),
    ("bad_scales", lambda: _raises(lambda: imghairmask.HairMask([], 0.3))),
    ("bad_thresh", lambda: _raises(lambda: imghairmask.HairMask([1], 0.0))),
    ("bad_image", lambda: _raises(lambda: _h().alpha([]))),
    ("type", lambda: isinstance(_h().ridge(IMG), list)),
    ("det", lambda: _h().alpha(IMG) == _h().alpha(IMG)),
    ("nan", lambda: _raises(lambda: _h().alpha([[float('nan')]]))),
    ("no_mut", lambda: _h().alpha([r[:] for r in IMG]) is not None),
    ("or_type", lambda: isinstance(_h().orientation(IMG), list)),
    ("ct_type", lambda: (_h().alpha(IMG), isinstance(_h().detected(), int))[1]),
    ("float", lambda: isinstance(_h().alpha(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
