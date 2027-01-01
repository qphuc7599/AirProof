"""Causal station-only estimation. No simulator state, event masks or device inputs."""

from common import check
import numpy as np


def calibrate(cells, readings, stencil):
    """Fit a smooth positive background with an isotropic moving plume and offset.
    Causal smoothing of the observed station panel, then damped Gauss-Newton
    per epoch. Time vectorization is separable except for the prefix fit.
    """
    check(
        readings.shape == (len(readings), len(cells))
        and len(readings) > 48
        and len(cells) >= 6
        and np.isfinite(readings).all(),
        "stations",
    )
    coords = np.indices((32, 32)).reshape(2, -1).T / 31
    xy = coords[cells]
    y = readings.copy().astype(float)
    for i in range(1, len(y)):
        y[i] = 0.5 * (readings[i] + y[i - 1])
    floor = np.median(np.sort(y[12:48], axis=1)[:, :4])
    z = np.maximum(y - floor - 1, 0)
    b = (z @ xy + 0.005) / (z.sum(1, keepdims=True) + 0.01)
    par = np.column_stack(
        (np.full(len(z), floor), np.maximum(z.max(1), 2), b, np.full(len(z), 0.24))
    )
    for k in range(9):
        off, amp, r, c, s = par.T[:, :, None]
        dr, dc = xy[:, 0] - r, xy[:, 1] - c
        d2 = dr * dr + dc * dc
        kernel = np.exp(-0.5 * d2 / s**2)
        scale = amp * kernel / s**2
        J = np.stack(
            (np.ones_like(kernel), kernel, scale * dr, scale * dc, scale * d2 / s), axis=-1
        )
        err = y - off - amp * kernel
        weights = np.minimum(1.0, (5 if k < 4 else 2.5) / np.maximum(abs(err), 1e-8))
        jt = (J * weights[:, :, None]).transpose(0, 2, 1)
        step = np.linalg.solve(
            jt @ J + np.diag([0.1, 0.07, 30.0, 30.0, 70.0]), jt @ err[:, :, None]
        )[:, :, 0]
        par = np.clip(par + 0.85 * step, [0, 0, -0.2, -0.2, 0.09], [60, 80, 1.2, 1.2, 0.5])
    off, amp, r, c, s = par[48:].T[:, :, None]
    a = off + amp * np.exp(-0.5 * ((coords[:, 0] - r) ** 2 + (coords[:, 1] - c) ** 2) / s**2)
    # Projection onto a lazy diffusion operator, leaving fitted mass unchanged.
    central, edge = stencil
    mass = float(central + 4 * edge)
    check(0 < mass <= 0.980001 and min(stencil) >= 0, "stencil")
    new_center = max(central, 0.70 * mass)
    return a, (float(new_center), float((mass - new_center) / 4)), par[48:]
