"""Exercise the actual full-length scoring dispatch including prefix removal."""

import stress as s
import numpy as np
import pytest


def test_full_clock():
    truth = np.broadcast_to(np.arange(672.0)[:, None], (672, 1024)).copy()
    p = truth.copy()
    p[:48] += 1000
    q = p.copy()
    q[-1] += 1.0
    scores = s.aligned(truth, (p, q))
    assert scores["live"]["rmse"] == 0.0 and scores["reconstructed"]["sse"] == 1024
    assert scores["live"]["events"] == 624 * 1024
    with pytest.raises(ValueError):
        s.aligned(truth, (p[48:], q[48:]))
