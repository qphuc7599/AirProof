from corroboration import confirm
from test_hidden import record, fire
from dataclasses import replace
import numpy as np


def test_strong_votes():
    x = [record(1, 0), record(2, 1), record(3, 2)]
    public = np.full((16, 1024), 12.0)

    def flags(records, d=0):
        return confirm(public, records, {r.nullifier: r.epoch + d for r in records})[0]

    assert fire(x).any() and not flags(x).any()
    x[0] = replace(x[0], value=29.0)
    assert not flags(x).any()
    x[1] = replace(x[1], value=29.0)
    assert flags(x)[0, 1, 0]
    assert not flags(x, 6)[0].any() and flags(x, 6)[1, 1, 0]
    assert not flags(x + [record(1, 0, 2, 25.0)])[0, 2, 0]
