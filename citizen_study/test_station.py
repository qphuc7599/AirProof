import numpy as np
from scipy import sparse
import pytest
from station_control import stations, update, context, j
from airproof.records import Observation


def test_innovation_timing():
    cells = np.array([32 * i + k for i in (0, 10, 21, 31) for k in (0, 10, 21, 31)])
    series = np.full((672, 16), 12.0)
    F = sparse.eye(1024, format="csr") * 0.9
    u = np.full((10, 1024), 1.2)
    y = update(F, u, np.full(1024, 12.0), 668, (cells, series))
    assert np.allclose(y, 12.0)
    series[670] += 4
    z = update(F, u, np.full(1024, 12.0), 668, (cells, series))
    assert np.array_equal(z[:2], y[:2])
    assert np.allclose(z[2], 13.0)
    assert np.allclose(z[4:], 0.9 * z[3:-1] + 1.2)


def test_inputs():
    with pytest.raises(ValueError):
        stations([Observation(1, 0, 1, 0, 1.0, 2.0, 1.0, 512, "n", 0, 0)])
    with pytest.raises(ValueError):
        stations([])


def test_signed_forcing():
    from types import SimpleNamespace

    F = sparse.eye(1024, format="csr") * 0.9
    m = SimpleNamespace(transition=F, exogenous_forcing=np.full((678, 1024), 3.2))
    cells = np.array([32 * i + k for i in (0, 10, 21, 31) for k in (0, 10, 21, 31)])
    sensors = (cells, np.full((672, 16), 12.0))
    for lo, hi in [("plume090", "plus010"), ("plume075", "plus025"), ("plume050", "plus050")]:
        l = context(lo, m, None, sensors)[1]
        f, u, prev, a, e0, e = context(hi, m, None, sensors)
        assert np.allclose((l + u) / 2, 3.2)
        assert np.allclose(f @ prev + u[0], a[0])
        assert not np.allclose(f @ e0 + u[0], e[0])
        assert np.allclose(f @ e[-2] + u[-1], e[-1])
