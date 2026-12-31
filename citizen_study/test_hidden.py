import hidden as h
from monitor import monitor
from hidden_analysis import test_bounds as bounds
import numpy as np
import pytest
from dataclasses import replace


def record(i, c, t=1, y=25.0):
    return h.Observation(i, t, c, 0, y, 2.0, 0.85, 512, f"{i}-{t}", t, t)


def fire(records, delay=0):
    return monitor(
        np.full((16, 1024), 12.0), records, {r.nullifier: r.epoch + delay for r in records}
    )[0]


def test_quorum():
    x = [record(1, 0), record(2, 1), record(3, 2)]
    assert fire(x)[0, 1, 0]
    assert not fire(x[:2]).any()
    assert not fire([replace(r, cell=0) for r in x]).any()
    assert not fire([replace(r, value=20.0) for r in x]).any()
    assert not fire(x + [record(i, 0, y=12.0) for i in range(4, 7)]).any()
    assert not fire([record(1, 0), record(1, 1, 2), record(1, 2, 3)]).any()
    assert not fire(x + [record(3, 2, 2, 12.0)])[0, 2, 0]
    with pytest.raises(ValueError):
        fire(x + x)
    with pytest.raises(ValueError):
        fire(x, 7)


def test_clock():
    x = [record(1, 0), record(2, 1), record(3, 2)]
    f = fire(x, 6)
    assert not f[0].any() and f[1, 1, 0] and not f[1, 0, 0] and not f[1, 7, 0]
    assert not fire(x)[:, :1].any()
    assert not fire([replace(r, epoch=8) for r in x])[:, :8].any()


def test_mask():
    t = np.full((672, 1024), 5.0)
    t[:48] = 20.0
    t[336, 32] = 30.0
    mask = np.zeros_like(t, bool)
    mask[336:360, 32] = True
    flags = np.zeros((2, 624, 1024), bool)
    flags[0, 288, 32] = True
    pair = np.full((2, 630, 1024), 5.0)
    s = h.assess(t, t, pair, flags, flags, mask)
    assert s["live"]["union"]["footprint"]["recall"] == 1.0
    assert s["live"]["twin"]["footprint"]["tp"] == 0
    assert s["reconstructed"]["union"]["footprint"]["recall"] == 0.0
    assert s["live"]["alarm"]["first_hit"] == 336
    with pytest.raises(ValueError):
        bounds([1] * 11)
