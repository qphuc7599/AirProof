"""Small deterministic checks, independent of confirmation outcomes."""

import numpy as np
import pytest
from guard_field import offsets, profile, paired, field
from guard_field import decide
from followup_field import censored_loss
from event_run import field as combine


def panel():
    n = 20
    bg = np.full((n, 1024), 12.0)
    z0 = np.array(
        [0, 30, 800, 990, 1, 28, 810, 991]
        + [32 * i + j for i in range(13, 19) for j in range(13, 19)]
    )
    t, u = np.indices((n, len(z0))).reshape(2, -1)
    z = z0[u]
    a = t + (u % 5 == 0) * 2
    v = 12.0 + np.where((u < 8) & (t >= 3), -12.0, 0.0)
    v += np.minimum(24, np.maximum(0, t - 4) * 3) * (
        (z // 32 >= 14) & (z // 32 < 18) & (z % 32 >= 14) & (z % 32 < 18)
    )
    return bg, t, z, u, a, v


def test_geography_and_late_readings():
    bg, t, z, u, a, v = panel()
    assert not offsets(bg, t, z, a, 24.0 - v.clip(max=12), 0).any()
    assert not offsets(bg, t, z % 16, a, v, 6).any()
    a[u < 8] += 1
    assert not offsets(bg, t, z, a, v, 0).any()
    assert np.array_equal(offsets(bg, t, z, a, v, 6), np.where(np.arange(len(bg)) < 3, 0, 12))
    assert not offsets(bg, t, z, a, v, 6)[:3].any()


@pytest.mark.parametrize("lag", [0, 6])
def test_prefix(lag):
    bg, t, z, u, a, v = panel()
    stencil = (0.612, 0.072)
    old, revised, offset = paired(bg, t, z, u, a, v, lag, stencil)
    assert offset.any() and revised
    stop = 15
    ok = (t < stop) & (a < stop + lag)
    _, part, delta = paired(bg[:stop], t[ok], z[ok], u[ok], a[ok], v[ok], lag, stencil)
    assert np.array_equal(offset[:stop], delta)
    assert [r for r, _ in revised if r[0] < stop] == [r for r, _ in part]
    assert np.array_equal(field(revised, bg)[:stop], field(part, bg[:stop]))
    same, new, o = paired(bg, t, z, u, a, np.maximum(12, v), lag, stencil)
    assert not o.any() and same is new
    inc = field(revised, bg)
    assert inc.max() <= 36
    assert np.all((combine(bg + 8, bg, inc) - (bg - 8)) <= 52)


def test_credential_profile_matches_exhaustive():
    rng = np.random.default_rng(421)
    ids = np.repeat(np.arange(8), 4)
    w = np.full(len(ids), 0.25)
    v = rng.normal(3, 7, len(ids))
    b = np.where(np.arange(len(ids)) % 4 == 0, 0.0, 12.0)
    sat = v >= 11
    mu = np.maximum(0, rng.normal(7, 4, len(ids)))
    corr, cost = profile(mu, v, b, sat, w, ids)
    for j in range(8):
        mask = ids == j
        vals = [
            np.dot(w[mask], censored_loss(mu[mask], (v + s * b)[mask], sat[mask])) + 5.5 * s
            for s in [0, 1]
        ]
        assert cost[j] == pytest.approx(min(vals))
        assert np.array_equal(corr[mask], (v + np.argmin(vals) * b)[mask])


def test_margins_and_bounds():
    row = [10, 24, 5, 37, 0, 0, 5, 3, 1, 30, 16, 6, 4, 12, 12, 3, 65, 25, 0, False, 0, 0]
    assert decide(row, "sparse")
    for k, v in ((3, 36), (17, 24.99), (18, 1), (5, 1), (4, 1)):
        r = row.copy()
        r[k] = v
        assert not decide(r, "sparse")
    assert row[3] - 24 > 12 and row[17] - 24 >= 1


def test_duplicates():
    bg, t, z, u, a, v = panel()
    with pytest.raises(ValueError):
        paired(bg, t, z, 0 * u, a, v, 0, (0.612, 0.072))


def test_onset_witness_and_fixed_geometry():
    row = [
        10,
        24,
        5,
        37,
        0,
        0,
        5,
        3,
        1,
        30,
        16,
        6,
        4,
        12,
        12,
        3,
        65,
        25,
        0,
        False,
        0,
        0,
        0,
        3,
        0,
        1.0,
        3,
    ]
    assert not decide(row)
    row[22] = 1
    assert decide(row)
    row[2] = -2
    assert not decide(row)
    row[20:22] = [5, 37]
    assert decide(row)
    for k, v in ((3, 36), (17, 24.999), (4, 1), (5, 1), (18, 1), (24, 1)):
        test = row.copy()
        test[k] = v
        assert not decide(test)


def test_new_arrival_witness():
    bg, t, z, u, a, v = panel()
    u = u.copy()
    u[(u > 7) & (t > 4)] += 100
    old, new, o = paired(bg, t, z, u, a, v, 0, (0.612, 0.072))
    assert any(decide(d) for d, _ in new)
    assert all(d[22] >= 1 and 0 <= d[25] <= 1 for d, _ in new if decide(d))
    assert field(new, bg).max() > 4
