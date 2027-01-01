"""Internal source detector. Only as-of information from selected observations."""

from common import check
import numpy as np
from scipy.ndimage import uniform_filter
from entrant_field import entering
from followup_field import AGES, dictionary, propose, credential_score, FOLDS, censored_loss


def fit(phi, area, obs, sat, w):
    """Profile amplitudes. Use a quadratic shortlist before robust scoring."""
    den = (phi * phi) @ w
    num = phi @ (w * obs)
    amp = np.clip(num / (den + 0.25), 0, 8)
    rank = num * amp - 0.5 * (den + 0.25) * amp**2 - 0.06 * amp * area
    keep = np.argsort(-rank, kind="stable")[:64]
    p = phi[keep]
    a = amp[keep]
    for _ in range(3):
        err = p * a[:, None] - obs
        weighted = w * np.minimum(1, 4 / np.maximum(abs(err), 1e-8))
        # Censored residuals provide a lower bound. Retain curvature at the boundary.
        target = np.where(sat & (err > 0), p * a[:, None], obs)
        a = np.clip((p * weighted * target).sum(1) / ((p**2 * weighted).sum(1) + 0.22), 0, 8)
    g = censored_loss(np.zeros_like(obs), obs, sat) - censored_loss(p * a[:, None], obs, sat)
    score = g @ w - 0.11 * a**2 - 0.06 * a * area[keep]
    which = int(score.argmax())
    return keep[which], a[which], g[which], score[which]


def evidence_peak(res, z, u, age):
    # Choose one decayed observation per credential and favor observed cells.
    weight = np.clip(res - 5.0, 0, 13) * (0.88**age)
    which = np.lexsort((-weight, u))
    best = which[np.r_[True, np.diff(u[which]) != 0]]
    points = np.bincount(z[best], weights=weight[best], minlength=1024).reshape(32, 32)
    small = uniform_filter(points, 3, mode="constant") * 9
    wide = uniform_filter(points, 5, mode="constant") * 25
    score = np.maximum(small, 0.63 * wide) + 0.35 * points
    peak = int(np.argmax(score))
    return peak, score.flat[peak]


def infer(bg, t, z, u, arrival, val, lag, stencil):
    n = len(bg)
    check(
        bg.shape == (n, 1024)
        and np.isfinite(bg).all()
        and lag in (0, 6)
        and t.shape == z.shape == u.shape == arrival.shape == val.shape
        and np.isfinite(val).all()
        and (abs(val) <= 50).all()
        and np.unique(t * 1000 + u).size == len(t)
        and (
            (t >= 0)
            & (t < n)
            & (arrival >= t)
            & (arrival <= t + 6)
            & (u >= 0)
            & (u < 1000)
            & (z >= 0)
            & (z < 1024)
        ).all(),
        "inputs",
    )
    order = np.argsort(t, kind="stable")
    t, z, u, arrival, val = [a[order] for a in (t, z, u, arrival, val)]
    res = val - bg[t, z]
    r, c = divmod(z, 32)
    cuts = t.searchsorted(np.arange(n + 1))
    mesh = np.arange(32)
    shapes, bank = dictionary(True, stencil)
    traces = []
    by_user = np.argsort(u, kind="stable")
    bounds = u[by_user].searchsorted(np.arange(1001))
    centered = res.copy()
    shifts = np.zeros(n)
    # Fixed per-acquisition estimates using only samples available at that epoch + lag.
    for i in range(n):
        avail = np.arange(cuts[i], cuts[i + 1])
        avail = avail[arrival[avail] <= i + lag]
        if len(avail) < 40:
            continue
        for direction in (1, -1):
            rr = direction * res[avail]
            tail = rr[(rr > 7) & (val[avail] < 50)]
            if len(tail) >= max(6, 0.075 * len(avail)):
                size = np.median(tail)
                shifts[i] = direction * size
                break
    for now in range(n):
        look = np.arange(cuts[max(0, now - 17)], cuts[now + 1])
        look = look[arrival[look] <= now + lag]
        # Delayed observations use the same shift estimate as their cohort.
        shift = shifts[t[look]]
        centered[look] = res[look]
        if shift.any():
            # Separate persistent credential effects from the group shift.
            # Exclude isolated ambiguous positives in a broadly biased epoch.
            latest = shift[np.flatnonzero(shift)[-1]]
            avg = np.median(shift[shift * latest > 0])
            cohort = look[shift * latest > 0]
            high = np.sign(avg) * res[cohort] > 0.53 * abs(avg)
            highcount = np.bincount(u[cohort[high]], minlength=1000)
            nobs = np.bincount(u[cohort], minlength=1000)
            persistent = (highcount >= 2) & (highcount >= 0.66 * nobs)
            likely = persistent[u[cohort]] | (high & (abs(res[cohort]) < abs(avg) + 5.5))
            if avg > 0:
                likely |= high & (nobs[u[cohort]] == 1)
            centered[cohort[likely]] -= avg
        hot = look[(t[look] >= now - 7) & (centered[look] > 5)]
        if len(hot) < 2:
            continue
        anchor, strength = evidence_peak(centered[hot], z[hot], u[hot], now - t[hot])
        if strength < 9:
            continue
        i, j = divmod(anchor, 32)
        near = (abs(r[look] - i) <= 5) & (abs(c[look] - j) <= 5)
        local = look[near]
        if len(local) < 3:
            continue
        positive_bias = bool(
            shift.any() and latest > 0 and np.mean(shifts[max(now - 2, 0) : now + 1] > 0) > 0.33
        )
        if positive_bias:
            # Saturated readings far from a local signal may hide device bias.
            if (centered[hot] > 7).sum() < 2 or strength < 14:
                continue
            # Use a smooth excess relative to the smaller of the two
            # possible residuals. Revisit the component after localization.
            shifted = local[shifts[t[local]] > 0]
            off = cohort[(abs(r[cohort] - i) > 2) | (abs(c[cohort] - j) > 2)]
            far = np.bincount(u[off], minlength=1000)
            fh = np.bincount(u[off[res[off] > 0.55 * avg]], minlength=1000)
            biased = (far > 0) & (fh >= 0.65 * far)
            clean = (far > 0) & (fh <= 0.35 * far)
            center = shifted[(abs(r[shifted] - i) <= 2) & (abs(c[shifted] - j) <= 2)]
            unknown = ~(biased[u[center]] | clean[u[center]])
            centered[center] = res[center] - avg * (biased[u[center]] + 0.24 * unknown)
        # Per-user weight cannot exceed one. Include older strong evidence.
        age = now - t[local]
        chosen = np.lexsort((age, u[local]))
        ids = u[local][chosen]
        _, count = np.unique(ids, return_counts=True)
        within = np.arange(len(ids)) - np.repeat(np.cumsum(count) - count, count)
        ix = np.sort(local[chosen[within < 4]])
        users = u[ix]
        if np.unique(users).size < 3:
            continue
        # Within a credential smooth over the recent track. Preserve the
        # unit mass bound and reduce dilution by old, uninformative records.
        raw_w = 0.91 ** (now - t[ix])
        w = raw_w / np.bincount(users, weights=raw_w)[users]
        obs = centered[ix]
        sat = val[ix] >= 50
        boxes, phi, areas = propose(anchor, r[ix], c[ix], now - t[ix], True, stencil)
        best, amp, gain, rank = fit(phi, areas, obs, sat, w)
        if rank < 18:
            continue
        k, y, x = boxes[best // len(AGES)]
        duration = AGES[best % len(AGES)]
        h, width = shapes[k]
        fitted = phi[best] * amp
        informative = fitted >= 1.0
        total = credential_score(gain, w, users, informative)
        if total.sum() <= 12:
            continue
        folds = FOLDS[users]
        cross = []
        shared = []
        for f in (0, 1):
            train = folds == f
            _, _, gain_f, _ = fit(phi, areas, obs, sat, w * train)
            cross.append(credential_score(gain_f, w, users, ~train).sum())
            # Conditional check at shared geometry. Refit amplitude on one
            # partition only, then inspect the other partition.
            _, _, conditional, _ = fit(
                phi[best : best + 1], areas[best : best + 1], obs, sat, w * train
            )
            shared.append(credential_score(conditional, w, users, ~train).sum())
        step = np.clip(
            amp
            * bank[
                k, duration, np.clip(24 + mesh[:, None] - y, 0, 48), np.clip(24 + mesh - x, 0, 48)
            ],
            0,
            36,
        )
        step[(abs(mesh[:, None] - y) > 18) | (abs(mesh - x) > 18)] = 0.0
        # Examine all recent records, including those excluded by the weight cap.
        expect = (
            amp
            * bank[
                k, np.maximum(0, duration - (now - t[local])), 24 + r[local] - y, 24 + c[local] - x
            ]
        )
        diff = expect - centered[local]
        recent = t[local] >= now - 9
        significant = (expect >= 6) & recent
        bad = significant & (diff > 5.5) & (val[local] < 50)
        severe = significant & (diff > 8) & (val[local] < 50)
        positive = significant & (centered[local] > 4)
        count_bad = len(np.unique(u[local][bad]))
        count_severe = len(np.unique(u[local][severe]))
        count_support = len(np.unique(u[local][positive]))
        high_cells = np.unique(z[local][positive]).size
        fresh = (now - t[local][positive]).min(initial=99)
        inside = (r[ix] >= y) & (r[ix] < y + h) & (c[ix] >= x) & (c[ix] < x + width)
        halo = credential_score(gain, w, users, ~inside & informative)
        # Independent location history for core witnesses. Halo support
        # and incoming credentials count at most once in this sum.
        recent_users = np.unique(users[inside & informative])
        tracks = {}
        for user in recent_users:
            ids = by_user[bounds[user] : bounds[user + 1]]
            tracks[user] = ids[(t[ids] >= now - 72) & (t[ids] <= now) & (arrival[ids] <= now + lag)]
        ent = entering(t, r, c, tracks, now - duration + 1, y, x, h, width)
        ext = credential_score(gain, w, users, informative & (~inside | ent[users]))
        # Compare anomalous and background observations in the same cell
        # on a short clock. Do not assume all devices have the same bias.
        raised = recent & (centered[local] > 8)
        normal = recent & (abs(centered[local]) < 3.5)
        conflict = False
        if raised.any() and normal.any():
            aa, bb = local[raised], local[normal]
            conflict = bool(
                (
                    (z[aa, None] == z[bb])
                    & (u[aa, None] != u[bb])
                    & (abs(t[aa, None] - t[bb]) <= 2)
                    & (centered[aa, None] - centered[bb] > 10)
                ).any()
            )
        if positive_bias:
            # A common additive error makes the persisted offsets ambiguous
            # within the emitting region. Use only contradictions that remain
            # with the original, uncorrected readings.
            raw_bad = significant & (expect - res[local] > 5.5) & (val[local] < 50)
            count_bad = len(np.unique(u[local][raw_bad]))
            count_severe = len(np.unique(u[local][raw_bad & (expect - res[local] > 8)]))
            # Require a contradiction that survives plausible offsets.
            aa = local[recent & (res[local] > avg + 8)]
            bb = local[recent & (abs(res[local]) < 3.5)]
            conflict = bool(
                (
                    (z[aa, None] == z[bb])
                    & (u[aa, None] != u[bb])
                    & (abs(t[aa, None] - t[bb]) <= 2)
                    & (res[aa, None] - res[bb] > avg + 10)
                ).any()
            )

        # Leave one contributing credential out at fixed geometry.
        score_loo = 0.0
        if h * width <= 12:
            relevant = np.unique(users[informative])
            for user in relevant:
                test = users == user
                _, _, improvement, _ = fit(
                    phi[best : best + 1], areas[best : best + 1], obs, sat, w * ~test
                )
                score_loo += np.clip((improvement * w * test).sum(), -12, 12)
        check(
            np.max(np.bincount(users, weights=w)) <= 1 + 1e-12
            and np.max(abs(total)) <= 12
            and np.max(abs(ext)) <= 12,
            "credential caps",
        )
        decision = [
            int(now),
            float(strength),
            float(min(cross)),
            float(total.sum()),
            int(count_bad),
            int(count_severe),
            int(count_support),
            int(high_cells),
            int(fresh),
            float(halo.sum()),
            int(h * width),
            int(duration),
            float(amp),
            int(y),
            int(x),
            int(k),
            float(rank),
            float(ext.sum()),
            int(conflict),
            bool(positive_bias),
            float(min(shared)),
            float(score_loo),
        ]
        traces.append((decision, step.ravel()))
    return traces


def decide(d, mode):
    (
        now,
        strength,
        cross,
        total,
        bad,
        severe,
        support,
        cells,
        fresh,
        halo,
        area,
        duration,
        amp,
        y,
        x,
        k,
        rank,
        ext,
        conflict,
        bias,
        shared,
        loo,
    ) = d
    early = total > 12 and support >= 2 and fresh <= 3 and rank >= 26
    if mode == "early":
        return early
    common = early and total > 36 and cross >= 4 and cells >= 2 and ext >= 25
    if mode == "plain":
        return common
    if mode == "strict":
        return common and bad == 0 and not conflict and support >= 4
    valid = severe == 0 and bad <= support // 10 and not conflict
    if mode == "adaptive":
        return common and valid
    if mode == "sparse":
        local = (
            early
            and not bias
            and area <= 12
            and total > 36
            and (shared >= 4 or loo > 36)
            and cells >= 2
            and ext >= 25
            and rank >= 45
        )
        return (common or local) and valid
    raise ValueError(mode)
