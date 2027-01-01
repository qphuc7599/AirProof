"""Tests of information separation, causality and fixed candidate support."""

from common import HERE, read
import numpy as np
import pytest
from adaptive_field import decide, infer
from adaptive_public import calibrate
from adaptive_run import predictions, MATRIX, fresh
from test_entrant import moving


def test_station_only_prefix_projection():
    cells = np.array([i * 32 + j for i in (0, 10, 21, 31) for j in (0, 10, 21, 31)])
    vals = np.random.default_rng(7).uniform(13, 30, (80, 16))
    a, op, _ = calibrate(cells, vals, (0, 0.22))
    changed = vals.copy()
    changed[64:] += 3
    b, _, _ = calibrate(cells, changed, (0, 0.22))
    np.testing.assert_array_equal(a[:16], b[:16])
    assert not np.array_equal(a[16:], b[16:])
    assert np.isclose(op[0] + 4 * op[1], 0.88) and op[0] > 0.6
    with pytest.raises(ValueError):
        calibrate(cells, vals, (0.8, 0.1))


def test_no_future_late_or_duplicate():
    bg, t, z, u, v = moving()
    args = (bg, t, z, u)
    full = infer(*args, t, v, 0, (0.62, 0.07))
    shifted = infer(*args, t + 6, v, 6, (0.62, 0.07))
    assert [r for r, _ in full] == [r for r, _ in shifted]
    x = predictions(full, bg)
    assert x["early"].max() > 4 and x["sparse"].max() <= 36
    assert not predictions(infer(*args, t + 6, v, 0, (0.62, 0.07)), bg)["early"][:11].any()
    trunc = t < 10
    part = infer(bg[:10], t[trunc], z[trunc], u[trunc], t[trunc], v[trunc], 0, (0.62, 0.07))
    assert [r for r, _ in full if r[0] < 10] == [r for r, _ in part]
    for a in (t - 1, t + 7):
        with pytest.raises(ValueError):
            infer(*args, a, v, 0, (0.62, 0.07))
    with pytest.raises(ValueError):
        infer(bg, t, z, 0 * u, t, v, 0, (0.62, 0.07))


def test_thresholds_and_contradictions():
    d = [0, 16, 6, 37, 0, 0, 3, 2, 1, 5, 9, 6, 3, 9, 10, 2, 51, 25, 0, False, 8, 38]
    assert decide(d, "sparse")
    for i, v in [(3, 36), (17, 24.999), (18, 1), (5, 1), (4, 1), (8, 4), (7, 1)]:
        changed = d.copy()
        changed[i] = v
        assert not decide(changed, "sparse")
    d[2] = 0
    assert decide(d, "sparse") and not decide(d, "adaptive")
    d[19] = True
    assert not decide(d, "sparse") and decide(d, "early")


def test_one_user_no_alarm():
    bg, t, z, u, v = moving()
    single = u == 0
    assert not infer(bg, t[single], z[single], u[single], t[single], v[single], 0, (0.62, 0.07))


def test_shifted_prefix():
    rng = np.random.default_rng(8)
    t = np.repeat(np.arange(24), 128)
    u = np.tile(np.arange(128), 24)
    z = rng.integers(0, 1024, len(t))
    bg = np.full((24, 1024), 20.0)
    v = 20 + 2 * rng.normal(size=len(t)) + 12 * ((t >= 8) & (u < 30))
    edited = v.copy()
    edited[t >= 16] = 45
    for lag in (0, 6):
        a = infer(bg, t, z, u, t, v, lag, (0.6, 0.07))
        b = infer(bg, t, z, u, t, edited, lag, (0.6, 0.07))
        assert [r for r, _ in a if r[0] < 16] == [r for r, _ in b if r[0] < 16]


def test_matrix():
    assert len(set(MATRIX)) == 18 and len(set(fresh)) == 12
    for prior in ("entrant", "event", "followup"):
        assert not set(fresh) & set(read(HERE / prior / "transport_design.json")["fresh"])
