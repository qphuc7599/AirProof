"""Known-answer checks for the isolated S2 correction."""

import numpy as np
import pytest
from common import HERE, read
from entrant_field import decisions, entering, infer
from followup_field import FOLDS, SHAPES, Rules, dictionary
from followup_field import infer as previous
from test_followup import fixture

RULES = Rules(**read(HERE / "entrant/design.json")["rules"])


def test_impossible_old_predicate():
    for onset in range(10):
        for earliest in range(11):
            for earlier_outside in range(earliest, 11):
                assert not (earliest > onset and earlier_outside < onset)


@pytest.mark.parametrize(
    "times,rows,answer",
    [
        ([0, 4], [1, 8], True),
        ([0, 3, 4], [1, 1, 8], True),
        ([0, 3, 4], [1, 8, 8], False),
        ([0, 2, 4], [1, 8, 8], False),
        ([4], [8], False),
        ([0, 4], [1, 10], False),
        ([0, 2], [1, 8], False),
    ],
)
def test_entry_requires_a_visible_transition(times, rows, answer):
    t = np.array(times)
    ok = entering(t, np.array(rows), np.full_like(t, 6), {90: np.arange(len(t))}, 3, 8, 5, 2, 2)
    assert bool(ok[90]) == answer and ok.sum() == int(answer)


def moving():
    n = 16
    coords = np.array([32 * i + j for i in range(14, 18) for j in range(14, 18)])
    t = np.repeat([0, *range(5, n)], len(coords))
    u = np.tile(np.arange(len(coords)), n - 4)
    z = np.tile(coords, n - 4)
    z[t == 0] = 2
    a = np.maximum(t - 3, 0)
    amp = dictionary(True)[1][3, a, 24 + z // 32 - 14, 24 + z % 32 - 14]
    b = np.full((n, 1024), 20.0)
    return b, t, z, u, np.minimum(50, 20.0 + 4 * amp)


def test_actual_decision_change_and_legacy_identity():
    b, t, z, u, v = moving()
    outputs, hist = infer(b, t, z, u, t, v, 0, RULES)
    old, original = previous(b, t, z, u, t, v, 0, RULES, stages=(3, 4, 5))
    np.testing.assert_array_equal(outputs[[2, 0, 1]], old[2:])
    assert [line[:4] + [line[8], line[5], line[9], line[10]] for line in hist] == original
    assert any(line[11] >= 3 and line[7] and not line[10] for line in hist)
    assert outputs[-1].max() > 4 and not outputs[1].any()
    assert outputs.min() >= 0 and outputs.max() <= 36


def test_no_late_or_future_inputs():
    b, t, z, u, v = moving()
    expected, logs = infer(b, t, z, u, t, v, 0, RULES)
    delayed, _ = infer(b, t, z, u, t + 6, v, 6, RULES)
    np.testing.assert_array_equal(delayed, expected)
    shifted, _ = infer(b, t, z, u, t + 6, v, 0, RULES)
    assert not shifted[:, :11].any()
    keep = t < 11
    partial, log = infer(b[:11], t[keep], z[keep], u[keep], t[keep], v[keep], 0, RULES)
    np.testing.assert_array_equal(expected[:, :11], partial)
    assert [line for line in logs if line[0] < 11] == log
    without = t > 0
    missing, _ = infer(b, t[without], z[without], u[without], t[without], v[without], 0, RULES)
    np.testing.assert_array_equal(missing[1], missing[4])


def test_fold_and_gates():
    b, t, z, u, v = fixture()
    mono = np.flatnonzero(FOLDS == 0)[u]
    assert not infer(b, t, z, mono, t, v, 0, RULES)[0].any()
    scores = np.full(4, 12.0)
    assert decisions(True, scores, np.array([12.0, 12.0, 1.0]), RULES) == (True, True)
    assert decisions(True, scores, np.array([12.0, 12.0]), RULES) == (True, False)
    assert decisions(True, scores[:3], scores, RULES) == (True, False)
    assert decisions(False, scores, scores, RULES) == (False, False)


def test_interior_templates_against_direct_stencil():
    for stencil in [(0.612, 0.072), (0.53, 0.1)]:
        shapes, bank = dictionary(True, stencil)
        assert shapes == SHAPES
        for k, (h, w) in enumerate(shapes):
            src = np.zeros((91, 91))
            src[45 : 45 + h, 45 : 45 + w] = 1.0
            field = np.zeros_like(src)
            for age in range(1, 33):
                near = field[:-2, 1:-1] + field[2:, 1:-1] + field[1:-1, :-2] + field[1:-1, 2:]
                field[1:-1, 1:-1] = (
                    src[1:-1, 1:-1] + stencil[0] * field[1:-1, 1:-1] + stencil[1] * near
                )
                np.testing.assert_allclose(
                    bank[k, age, 19:35, 19:35], field[40:56, 40:56], atol=1e-10
                )
