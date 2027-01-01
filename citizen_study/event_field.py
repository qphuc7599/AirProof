"""Causal nonnegative sparse-source fit, independent of event labels and scoring masks."""

from common import check
import numpy as np
from functools import lru_cache


@lru_cache(None)
def kernels():
    # Translation-invariant dictionary for interior sources, infinite-grid approximation.
    a = np.zeros((3, 49, 49))
    src = a.copy()
    for j, w in enumerate((3, 4, 5)):
        src[j, 24 : 24 + w, 24 : 24 + w] = 1
    bank = [a]
    for t in range(32):
        a = (
            0.612 * a
            + 0.072 * (np.roll(a, 1, 1) + np.roll(a, -1, 1) + np.roll(a, 1, 2) + np.roll(a, -1, 2))
            + src
        )
        bank.append(a)
    return np.array(bank).transpose(1, 0, 2, 3)


def loss(e):
    v = np.abs(e)
    return np.minimum(v, 4) ** 2 * 0.5 + 4 * np.maximum(v - 4, 0)


def fit(x, y, ages, res, censored, weight, fold, anchor):
    # Search translations in the neighborhood of the highest supported excess.
    i, k = anchor
    boxes = [
        (w, r, c)
        for w in (3, 4, 5)
        for r in range(max(0, i - w + 1), min(i + 1, 33 - w))
        for c in range(max(0, k - w + 1), min(k + 1, 33 - w))
    ]
    ix = np.array(boxes)
    widths, rs, cs = ix.T
    durations = np.array([3, 5, 7, 9, 11, 13, 16, 19, 22, 25, 29, 32])
    bank = kernels()
    dx = 24 + x[None, :] - rs[:, None]
    dy = 24 + y[None, :] - cs[:, None]
    phi = bank[
        widths[:, None, None] - 3,
        np.maximum(0, durations[None, :, None] - ages),
        dx[:, None, :],
        dy[:, None, :],
    ].reshape(-1, len(x))

    # A small ridge, area and perimeter penalties. Right-censored readings
    # contribute only when the prediction is below the saturation level.
    def infer(weights):
        a = (phi * (weights * res)).sum(1) / ((phi**2 * weights).sum(1) + 1.0)
        for _ in range(3):
            err = phi * a[:, None] - res
            s = weights * np.minimum(1.0, 4 / np.maximum(abs(err), 1.0e-8))
            s *= ~(censored & (err > 0))
            a = np.clip((phi * s * res).sum(1) / ((phi**2 * s).sum(1) + 0.6), 0, 7)
        err = phi * a[:, None] - res
        err = np.where(censored & (err > 0), 0, err)
        benefit = loss(res) - loss(err)
        size = np.repeat(widths, len(durations))
        score = (
            (benefit * weights).sum(1) - 0.30 * a * a - 0.13 * a * size * size - 0.08 * a * 4 * size
        )
        best = int(score.argmax())
        return best, a[best], benefit[best]

    best, amp, _ = infer(weight)
    w, r, c = boxes[best // len(durations)]
    duration = int(durations[best % len(durations)])
    # Cross-fit amplitudes and boxes in both directions within a shared candidate region.
    passes = []
    for f in (0, 1):
        train = fold == f
        _, _, improve = infer(weight * train)
        passes.append(float((improve * weight * ~train).sum()))
    mesh = np.arange(32)
    h = (
        bank[w - 3, duration, np.clip(24 + mesh[:, None] - r, 0, 48), np.clip(24 + mesh - c, 0, 48)]
        * amp
    )
    h[(abs(mesh[:, None] - r) > 18) | (abs(mesh - c) > 18)] = 0.0
    return np.clip(h.ravel(), 0, 36), min(passes), [int(w), int(r), int(c), duration, float(amp)]


def estimate(prior, t, z, u, a, values, lag=0):
    """All times relative to the start of the scoring period. No access to truth or AP."""
    n = len(prior)
    check(prior.shape == (n, 1024) and np.isfinite(prior).all(), "prior")
    check(
        all(v.shape == t.shape for v in [u, z, a, values])
        and np.isfinite(values).all()
        and np.all(
            (0 <= t)
            & (t < n)
            & (0 <= z)
            & (z < 1024)
            & (t <= a)
            & (a <= t + 6)
            & (u >= 0)
            & (u < 1000)
        )
        and np.unique(t * 1000 + u).size == len(t)
        and lag in (0, 6),
        "invalid evidence",
    )
    order = np.argsort(t, kind="stable")
    t, z, u, a, values = [v[order] for v in (t, z, u, a, values)]
    residual = values - prior[t, z]
    x, y = z // 32, z % 32
    fold = np.random.default_rng(91551).permutation(1000)[u] % 2
    # Previous observations sorted by user and acquisition, as-of filtered below.
    user_order = np.argsort(u, kind="stable")
    starts = np.searchsorted(u[user_order], np.arange(1001))
    cuts = t.searchsorted(np.arange(n + 1))
    estimates = np.zeros((2, n, 1024))
    log = []
    # Sparse search only after a spatial coincidence of distinct users.
    for now in range(n):
        sl = slice(cuts[max(0, now - 8)], cuts[now + 1])
        hot = np.flatnonzero((a[sl] <= now + lag) & (residual[sl] > 15.5)) + sl.start
        if len(hot) < 2:
            continue
        hot = hot[::-1][np.unique(u[hot[::-1]], return_index=True)[1]]
        if len(hot) < 2:
            continue
        near = (abs(x[hot, None] - x[hot]) <= 3) & (abs(y[hot, None] - y[hot]) <= 3)
        # Freeze proposal support before a local numerical fit. Two strong
        # users, plus an independent fold and spatial corroboration for H.
        viable = (near @ (residual[hot] > 17).astype(int) >= 2) & (residual[hot] > 17)
        if not viable.any():
            continue
        ranked = near @ np.minimum(residual[hot] - 12, 12)
        anchor = hot[int(np.argmax(np.where(viable, ranked, -1)))]
        i, k = x[anchor], y[anchor]
        pool = slice(cuts[max(0, now - 21)], cuts[now + 1])
        ix = (
            np.flatnonzero(
                (a[pool] <= now + lag) & (abs(x[pool] - i) <= 5) & (abs(y[pool] - k) <= 5)
            )
            + pool.start
        )
        # Use at most two most recent acquisitions per credential inside
        # the local fit. Time order and selection clocks have already been enforced.
        rev = ix[::-1]
        keep = np.unique(u[rev], return_index=True)[1]
        remainder = np.delete(rev, keep)
        second = np.unique(u[remainder], return_index=True)[1]
        ix = np.sort(np.r_[rev[keep], remainder[second]])
        ids = u[ix]
        # One unit of total fit weight per credential per local solve.
        weight = 1.0 / np.bincount(ids)[ids]
        # Robust bias estimate from at most 9 previous, available, off-patch readings.
        # This calibrates only the internal branch. No flag or label enters the AP field.
        offsets = np.zeros(1000)
        for uid in np.unique(ids):
            ind = user_order[starts[uid] : starts[uid + 1]]
            outside = (abs(x[ind] - i) > 4) | (abs(y[ind] - k) > 4)
            observed = ind[(t[ind] < now) & (t[ind] >= now - 96) & (a[ind] <= now + lag) & outside][
                -9:
            ]
            if len(observed) >= 4:
                med = np.median(residual[observed])
                if abs(med) > 6:
                    offsets[uid] = np.clip(med, -15.0, 15.0)
        adjusted = residual[ix] - offsets[ids]
        h, gain, pars = fit(
            x[ix], y[ix], now - t[ix], adjusted, values[ix] >= 50, weight, fold[ix], (i, k)
        )
        estimates[0, now] = h
        nearby = hot[(abs(x[hot] - i) <= 3) & (abs(y[hot] - k) <= 3)]
        nearby = nearby[residual[nearby] - offsets[u[nearby]] > 13]
        strong = nearby[residual[nearby] - offsets[u[nearby]] > 16]
        recent = int(max(t[nearby], default=-100))
        accepted = (
            len(strong) >= 2
            and len(set(fold[nearby])) == 2
            and len(set(z[nearby])) >= 2
            and gain > 12
            and now - recent <= 2
        )
        if accepted:
            estimates[1, now] = h
        log.append([int(now), bool(accepted), float(gain), *pars])
    return estimates, log
