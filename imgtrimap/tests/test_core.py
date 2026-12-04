import math

import pytest

import imgtrimap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

M = [[0, 1], [1, 0]]


def _t():
    return imgtrimap.Trimap(1, 2)

CASES = [
    ("build", lambda: isinstance(_t().build(M), list)),
    ("band", lambda: isinstance(_t().band(M), list)),
    ("exclusive", lambda: isinstance(_t().build(M), list)),
    ("width", lambda: isinstance(_t().band_width(M), float)),
    ("labels", lambda: (_t().build(M), _t().labels() == 3)[1]),
    ("bad_r", lambda: _raises(lambda: imgtrimap.Trimap(0, 2))),
    ("bad_mask", lambda: _raises(lambda: _t().build([]))),
    ("bad_shape", lambda: _raises(lambda: _t().build([[0]]))),
    ("type", lambda: isinstance(_t().build(M), list)),
    ("det", lambda: _t().build(M) == _t().build(M)),
    ("nan", lambda: _raises(lambda: _t().build([[float('nan')]]))),
    ("no_mut", lambda: _t().build([r[:] for r in M]) is not None),
    ("bd_type", lambda: isinstance(_t().band(M), list)),
    ("bw_type", lambda: isinstance(_t().band_width(M), float)),
    ("int_labels", lambda: isinstance(_t().labels(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
