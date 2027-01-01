"""Regression checks for causal source inference and fixed-proposal certificates."""

import numpy as np
import pytest
from followup_field import infer, margin, censored_loss, Rules, dictionary


def fixture():
    hours = 12
    coords = np.array(
        [14 * 32 + 14, 14 * 32 + 15, 15 * 32 + 14, 15 * 32 + 15, 14 * 32 + 16, 15 * 32 + 16]
    )
    t = np.repeat(np.arange(hours), len(coords))
    cell = np.tile(coords, hours)
    uid = np.tile(np.arange(len(coords)), hours)
    bg = np.full((hours, 1024), 25.0)
    h = dictionary(True)[1][3, t + 1, 24 + cell // 32 - 14, 24 + cell % 32 - 14]
    vals = np.clip(25.0 + h * 5.0, -50, 50)
    return bg, t, cell, uid, vals


def test_sequential_prefix_and_arrival():
    b, t, z, u, v = fixture()
    r, _ = infer(b, t, z, u, t, v, 0, Rules(10, 5, 2))
    assert r.max() > 4 and r.min() >= 0 and r.max() <= 36
    edit = v.copy()
    edit[t >= 6] = 0
    altered, _ = infer(b, t, z, u, t, edit, 0, Rules(10, 5, 2))
    np.testing.assert_array_equal(r[:, :6], altered[:, :6])
    late, _ = infer(b, t, z, u, t + 6, v, 0, Rules(10, 5, 2))
    assert not late[:, :6].any()
    reconstruct, _ = infer(b, t, z, u, t + 6, v, 6, Rules(10, 5, 2))
    np.testing.assert_array_equal(r, reconstruct)


def test_invalid_selection_fails():
    b, t, z, u, v = fixture()
    for indices, received in ((u * 0, t), (u, t - 1), (u, t + 7)):
        with pytest.raises(ValueError):
            infer(b, t, z, indices, received, v, 0)


def test_saturated_value_is_right_censored_and_bounded_score():
    m = np.linspace(-100, 80, 2001)[:, None]
    loss = censored_loss(m, np.array([50.0]), np.array([True]))[:, 0]
    slope = np.diff(loss) / np.diff(m[:, 0])
    assert (slope <= 1e-12).all() and abs(slope).max() < 4.75
    assert loss[-1] < 1e-40


def test_certificate_is_valid_for_unchanged_other_scores():
    s = np.array([12.0, 12.0, 11.0, 10.0, 8.0, -4.0])
    for count in (0, 1, 2):
        modified = s.copy()
        modified[:count] = -12
        assert modified.sum() >= margin(s, count)
    assert margin(s, 1) > 12 and margin(s, 2) < 12
