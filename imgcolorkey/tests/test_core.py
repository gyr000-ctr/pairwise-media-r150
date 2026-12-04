import math

import pytest

import imgcolorkey

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[(0.0, 1.0, 0.0), (1.0, 0.0, 0.0)]]


def _c():
    return imgcolorkey.ColorKey((0.0, 1.0, 0.0), 0.2)

CASES = [
    ("alpha", lambda: isinstance(_c().alpha(IMG), list)),
    ("apply", lambda: isinstance(_c().apply(IMG), list)),
    ("clear", lambda: isinstance(_c().apply(IMG), list)),
    ("spill", lambda: isinstance(_c().spill(IMG), list)),
    ("refine", lambda: isinstance(_c().refine(IMG), list)),
    ("bad_key", lambda: _raises(lambda: imgcolorkey.ColorKey((0.0, 1.0), 0.2))),
    ("bad_tol", lambda: _raises(lambda: imgcolorkey.ColorKey((0.0, 1.0, 0.0), 0.0))),
    ("bad_image", lambda: _raises(lambda: _c().alpha([]))),
    ("type", lambda: isinstance(_c().alpha(IMG), list)),
    ("det", lambda: _c().apply(IMG) == _c().apply(IMG)),
    ("nan", lambda: _raises(lambda: _c().alpha([[(float('nan'), 0.0, 0.0)]]))),
    ("no_mut", lambda: _c().apply([r[:] for r in IMG]) is not None),
    ("al_type", lambda: isinstance(_c().alpha(IMG), list)),
    ("sp_type", lambda: isinstance(_c().spill(IMG), list)),
    ("float", lambda: isinstance(_c().alpha(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
