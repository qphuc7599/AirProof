from joint import advance, solve, fitted, patch, backbone, reg, old, protocol, selected
from scoring import score
from common import check
from airproof.records import Observation
from airproof.config import with_overrides
from airproof.simulator import generate_world
from dataclasses import replace
import numpy as np
from scipy import sparse
import pytest


def test_causal():
    F = sparse.eye(1024, format="csr") * 0.9
    u = np.full((12, 1024), 1.2)
    init = np.full(1024, 12.0)
    a = advance(init, F, u)
    b, info = solve(a, init, F, u, (), {})
    assert info["used"] == 0 and np.allclose(b[0], a)
    r = Observation(0, 2, 3, 0, 17.0, 2.0, 0.85, 512, "id", 2, 2)
    d, info = solve(a, init, F, u, [r], {"id": 5}, True)
    assert info["used"] == 1 and info["residual_max"] == 0 and np.array_equal(d[0][:5], a[:5])
    assert d[1][2, 3] > a[2, 3]
    u[9:] += 1
    later = advance(init, F, u)
    z, _ = solve(later, init, F, u, [r], {"id": 5}, True)
    assert np.array_equal(z[0][:9], d[0][:9]) and np.array_equal(z[1][:3], d[1][:3])
    with pytest.raises(ValueError):
        solve(later, init, F, u, [r], {"id": 1})
    with pytest.raises(ValueError):
        solve(later, init, F, u, [r], {"id": 9})
    with pytest.raises(ValueError):
        solve(later, init, F, u + 1, (), {}, True)


def test_backbone_prefix():
    cfg = with_overrides(
        old._config(reg, "severe_clean"),
        {"world.agents": 12, "world.steps": 56, "attack.start_epoch": 51},
    )
    seed = protocol["smoke_seed"]
    w = generate_world(cfg, seed)
    refs = w.reference_observations
    m = backbone(refs, w.public_meteorology, cfg, seed)
    other = backbone(
        tuple(replace(r, value=r.value + 12) if r.epoch >= 51 else r for r in refs),
        w.public_meteorology,
        cfg,
        seed,
    )
    assert np.array_equal(m[:51], other[:51]) and not np.array_equal(m[51:], other[51:])
    F, u, detail = fitted(m[:48])
    assert detail["self_weight"] + detail["neighbour_weight"] <= 0.980001
    assert (u >= 0).all()
    with pytest.raises(ValueError):
        fitted(m)


def test_hidden():
    F = 0.9 * sparse.eye(1024, format="csr")
    t = np.full((672, 1024), 12.0)
    changed, _, _, mask = patch(t, (), {}, F, [])
    assert np.array_equal(changed[:336], t[:336]) and mask.sum() == 384
    assert changed[336, 462] == 16 and 12 < changed[360, 462] < changed[359, 462]


def test_score():
    m = score(np.array([0.0, 1.0, 2.0]), np.array([1.0, 0.0, 2.0]), 1.0)
    assert m["events"] == 2 and m["tp"] == 1 and m["fp"] == 1 and m["recall"] == 0.5
    assert score(np.array([0]), np.array([1]), 2)["recall"] is None
    with pytest.raises(ValueError):
        score(np.array([1]), np.array([np.nan]), 1)
