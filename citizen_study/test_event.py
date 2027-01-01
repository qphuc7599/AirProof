import pytest
import numpy as np
from event_field import estimate, kernels
from event_run import evaluate, field, scenario
from event_report import interval, sign
from airproof.field import grid_laplacian
from scipy import sparse


def fixture():
    t = np.repeat(np.arange(13), 5)
    a = t.copy()
    z = 32 * 14 + 14 + np.tile([0, 1, 32, 33, 66], 13)
    u = np.tile([1, 2, 3, 4, 5], 13)
    p = np.full((13, 1024), 16.0)
    v = np.minimum(50, 16 + 4 * kernels()[1, t + 1, 24 + z // 32 - 14, 24 + z % 32 - 14])
    return p, t, z, u, a, v


def test_forward_response():
    F = 0.90 * (sparse.eye(1024) - 0.08 * grid_laplacian(32))
    for w in [3, 4, 5]:
        src = np.zeros((32, 32))
        src[14 : 14 + w, 14 : 14 + w] = 1
        state = np.zeros(1024)
        for j in range(1, 13):
            state = F @ state + src.ravel()
            assert np.allclose(state.reshape(32, 32)[9:23, 9:23], kernels()[w - 3, j, 19:33, 19:33])


def test_no_future_or_late_contamination():
    p, t, z, u, a, v = fixture()
    ref, _ = estimate(p, t, z, u, a, v)
    assert ref[1].max() > 12 and 0 <= ref.min() <= ref.max() <= 36
    later = v.copy()
    later[t >= 10] = -50
    changed, _ = estimate(p, t, z, u, a, later)
    assert np.array_equal(changed[:, :10], ref[:, :10])
    delayed, _ = estimate(p, t, z, u, a + 6, v)
    assert not delayed[:, :7].any()
    closed, _ = estimate(p, t, z, u, a + 6, v, 6)
    assert np.array_equal(closed, ref)
    revised, _ = estimate(p, t, z, u, a, later, 6)
    assert np.array_equal(revised[:, :10], closed[:, :10])


def test_no_duplicate_or_invalid_time():
    p, t, z, u, a, v = fixture()
    for invalid in (a - 1, a + 7):
        with pytest.raises(ValueError):
            estimate(p, t, z, u, invalid, v)
    with pytest.raises(ValueError):
        estimate(p, t, z, u * 0, a, v)


def test_one_credential_and_one_fold_cannot_confirm():
    p, t, z, u, a, v = fixture()
    one = u == 1
    assert not estimate(p, t[one], z[one], u[one], a[one], v[one])[0].any()
    ids = np.flatnonzero(np.random.default_rng(91551).permutation(1000) % 2 == 1)[:6]
    assert not estimate(p, t, z, ids[u], a, v)[0][1].any()


def test_diameter_and_empty():
    ap = np.arange(0.0, 60.0)
    bg = ap + 10
    assert np.array_equal(field(ap, bg, ap * 0), ap)
    assert (field(ap + 16, bg, np.full_like(bg, 36)) <= ap + 52).all()
    assert interval([None] * 12)["mean"] is None
    assert sign([1] * 12)["p"] == 1 / 4096
    assert sign([0] * 12)["p"] == 1


def test_central_and_adversarial_scenarios():
    p, t, z, u, a, v = fixture()
    b = dict(
        t=t + 336,
        z=z,
        a=a + 336,
        uid=u,
        affected=u < 3,
        noise=v * 0,
        nominal=np.full((672, 1024), 15.0),
        hidden=np.full((672, 1024), 39.0),
        foot=np.zeros((672, 1024), bool),
    )
    b["foot"][336:360, 480:496] = True
    for name in ("cluster", "mimic", "large_bias", "absent_positive"):
        x, mask, y = scenario(b, name, None)
        assert np.array_equal(x, b["nominal"]) and np.max(y) > 15
    x, mask, y = scenario(b, "hidden_negative", None)
    assert y.min() == 27 and y.max() == 39
    F = 0.90 * (sparse.eye(1024) - 0.08 * grid_laplacian(32))
    for name, size in (("small", 162), ("wide", 750), ("rectangle", 396)):
        x, mask, y = scenario(b, name, F)
        assert mask.sum() == size and x.max() > 15


def test_actual_scoring_semantics():
    truth = np.full((672, 1024), 12.0)
    mask = np.zeros_like(truth, dtype=bool)
    mask[336:360, 0:2] = 1
    truth[:48] = 30
    truth[mask] = 40.0
    bg = np.full((624, 1024), 12.0)
    h = np.full((2, 624, 1024), 0.0)
    h[:, 288:312, :2] = 28.0
    scored = evaluate(truth, mask, bg, h, bg, np.zeros_like(bg, bool))
    assert len(scored) == 13 and scored["AP"]["local"]["tp"] == 0
    assert scored["H"]["local"]["sse"] == 0 and scored["H"]["grid"]["tp"] == 48
    assert scored["H_alarm"]["local"]["first"] == 0
    assert scored["H_new"]["grid"]["fp"] == 0
    assert scored["F_alarm"]["local"]["first"] is None
