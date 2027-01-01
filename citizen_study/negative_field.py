"""Negative-offset extension of the private sparse detector, with no simulator inputs."""

from common import check
import numpy as np
from adaptive_field import infer, fit, decide, evidence_peak
from entrant_field import entering
from followup_field import AGES, dictionary, propose, credential_score, FOLDS, censored_loss


def offsets(bg, t, z, arrival, val, lag):
    """Per-acquisition, immutable as of i + lag. Require widespread lower-tail readings."""
    check(lag in (0, 6), "lag")
    order = np.argsort(t, kind="stable")
    cuts = t[order].searchsorted(np.arange(len(bg) + 1))
    delta = np.zeros(len(bg))
    res = val - bg[t, z]
    for i in range(len(bg)):
        ix = order[cuts[i] : cuts[i + 1]]
        ix = ix[(arrival[ix] <= i + lag) & (val[ix] > -50)]
        if len(ix) < 24:
            continue
        lo = ix[res[ix] < -7]
        if len(lo) < max(5, 0.08 * len(ix)):
            continue
        if np.unique(2 * (z[lo] // 512) + (z[lo] % 32) // 16).size < 3:
            continue
        b = -np.median(res[lo])
        if 8 <= b <= 20:
            delta[i] = b
    # Bridge short gaps prospectively, never backfill a missed clock.
    out = np.zeros_like(delta)
    for i in range(len(bg)):
        if delta[max(0, i - 3) : i + 1].any():
            recent = delta[max(0, i - 9) : i + 1]
            out[i] = np.median(recent[recent > 0])
    return out


def profile(expected, obs, b, sat, w, uid):
    """Penalized track-wise two-state Huber fit. One offset per credential."""
    loss = censored_loss(expected, obs, sat)
    alt = censored_loss(expected, obs + b, sat)
    improvement = np.bincount(uid, weights=(loss - alt) * w, minlength=1000)
    biased = improvement > 5.5
    return obs + biased[uid] * b, np.minimum(
        np.bincount(uid, weights=w * loss, minlength=1000),
        np.bincount(uid, weights=w * alt, minlength=1000) + 5.5,
    )


def repair(bg, t, z, u, arrival, val, lag, stencil, offset):
    order = np.argsort(t, kind="stable")
    t, z, u, arrival, val = [a[order] for a in (t, z, u, arrival, val)]
    res = val - bg[t, z]
    r, c = divmod(z, 32)
    cuts = t.searchsorted(np.arange(len(bg) + 1))
    mesh = np.arange(32)
    shapes, bank = dictionary(True, stencil)
    traces = []
    by_user = np.argsort(u, kind="stable")
    bounds = u[by_user].searchsorted(np.arange(1001))
    for now in np.flatnonzero(offset):
        look = np.arange(cuts[max(0, now - 17)], cuts[now + 1])
        look = look[arrival[look] <= now + lag]
        # Require positive raw residuals from two different credentials before fitting.
        hot = look[(t[look] >= now - 7) & (res[look] > 5)]
        if len(hot) < 2:
            continue
        anchor, strength = evidence_peak(res[hot], z[hot], u[hot], now - t[hot])
        if strength < 9:
            continue
        i, j = divmod(anchor, 32)
        local = look[(abs(r[look] - i) <= 5) & (abs(c[look] - j) <= 5)]
        witness = local[(res[local] > 5) & (t[local] >= now - 7)]
        if len(local) < 3 or np.unique(u[witness]).size < 2:
            continue
        age = now - t[local]
        chosen = np.lexsort((age, u[local]))
        _, count = np.unique(u[local][chosen], return_counts=True)
        within = np.arange(len(local)) - np.repeat(np.cumsum(count) - count, count)
        take = np.sort(chosen[within < 4])
        ix = local[take]
        users = u[ix]
        if np.unique(users).size < 3:
            continue
        raw_w = 0.91 ** (now - t[ix])
        w = raw_w / np.bincount(users, weights=raw_w)[users]
        boxes, phi, areas = propose(anchor, r[ix], c[ix], now - t[ix], True, stencil)
        sat = val[ix] >= 50
        b = offset[now] * (offset[t[local]] > 0)
        obs, null = profile(np.zeros_like(w), res[ix], b[take], sat, w, users)
        for iteration in range(4):
            best, amp, _, rank = fit(phi, areas, obs, sat, w)
            fitted = phi[best] * amp
            update, risk = profile(fitted, res[ix], b[take], sat, w, users)
            if np.array_equal(update, obs) or iteration == 3:
                break
            obs = update
        if rank < 18:
            continue
        total = np.clip(null - risk, -12, 12)
        if total.sum() <= 12:
            continue
        k, y, x = boxes[best // len(AGES)]
        duration = AGES[best % len(AGES)]
        h, width = shapes[k]
        informative = fitted >= 1

        # Conditional scores with nuisance offset profiled under BOTH hypotheses.
        def gain(mu, mask):
            _, loss0 = profile(np.zeros_like(w), res[ix], b[take], sat, w * mask, users)
            _, loss1 = profile(mu, res[ix], b[take], sat, w * mask, users)
            return np.clip(loss0 - loss1, -12, 12)

        total = gain(fitted, informative)
        if total.sum() <= 12:
            continue
        folds = FOLDS[users]
        cross = []
        shared = []
        for f in (0, 1):
            train = folds == f
            for indices, record in ((slice(None), cross), (slice(best, best + 1), shared)):
                # Restart from the null to avoid cross-fold label leakage.
                obs0, _ = profile(np.zeros_like(w), res[ix], b[take], sat, w, users)
                for _ in range(3):
                    q, a, _, _ = fit(phi[indices], areas[indices], obs0, sat, w * train)
                    pred = phi[indices][q] * a
                    new, _ = profile(pred, res[ix], b[take], sat, w, users)
                    if np.array_equal(new[train], obs0[train]):
                        break
                    obs0 = new
                record.append(gain(pred, ~train).sum())
        step = np.clip(
            amp
            * bank[
                k, duration, np.clip(24 + mesh[:, None] - y, 0, 48), np.clip(24 + mesh - x, 0, 48)
            ],
            0,
            36,
        )
        step[(abs(mesh[:, None] - y) > 18) | (abs(mesh - x) > 18)] = 0
        expect = amp * bank[k, np.maximum(0, duration - age), 24 + r[local] - y, 24 + c[local] - x]
        wl = 0.91**age
        wl /= np.bincount(u[local], weights=wl)[u[local]]
        # Classify out-of-window (for fitting) contradictions with equal
        # treatment of devices having a short offset-exposed track.
        exposed = offset[t[local]] > 0
        track_mass = np.bincount(u[local], weights=wl * exposed)[u[local]]
        corrected, _ = profile(
            expect,
            res[local],
            b,
            val[local] >= 50,
            wl * exposed / np.maximum(1e-9, track_mass),
            u[local],
        )
        # A credential with low residual at the core may be perfectly
        # honest. Check it against contemporaneous off-source readings.
        outliers = np.unique(u[local][(corrected > res[local]) & (expect >= 6)])
        for user in outliers:
            remote = look[
                (u[look] == user)
                & (offset[t[look]] > 0)
                & ((abs(r[look] - i) > 5) | (abs(c[look] - j) > 5))
            ]
            if len(remote) and np.median(res[remote]) > -0.35 * offset[now]:
                mask = u[local] == user
                corrected[mask] = res[local[mask]]
        diff = expect - corrected
        recent = age <= 9
        significant = (expect >= 6) & recent
        bad = significant & (diff > 5.5) & (val[local] < 50)
        severe = bad & (diff > 8)
        positive = significant & (corrected > 4)
        count_bad = np.unique(u[local][bad]).size
        count_severe = np.unique(u[local][severe]).size
        count_support = np.unique(u[local][positive]).size
        high_cells = np.unique(z[local][positive]).size
        fresh = age[positive].min(initial=99)
        inside = (r[ix] >= y) & (r[ix] < y + h) & (c[ix] >= x) & (c[ix] < x + width)
        halo = gain(fitted, ~inside & informative)
        tracks = {}
        for user in np.unique(users[inside & informative]):
            ids = by_user[bounds[user] : bounds[user + 1]]
            tracks[user] = ids[(t[ids] >= now - 72) & (t[ids] <= now) & (arrival[ids] <= now + lag)]
        ent = entering(t, r, c, tracks, now - duration + 1, y, x, h, width)
        ext = gain(fitted, informative & (~inside | ent[users]))
        aa = np.flatnonzero(recent & (corrected > 8))
        bb = np.flatnonzero(recent & (abs(corrected) < 3.5))
        za, ua, ta = z[local], u[local], t[local]
        conflict = bool(
            (
                (za[aa, None] == za[bb])
                & (ua[aa, None] != ua[bb])
                & (abs(ta[aa, None] - ta[bb]) <= 2)
                & (corrected[aa, None] - corrected[bb] > 10)
                & (corrected[aa, None] - corrected[bb] - (expect[aa, None] - expect[bb]) > 6)
            ).any()
        )
        loo = 0.0
        if h * width <= 12:
            for user in np.unique(users[informative]):
                test = users == user
                _, a, _, _ = fit(
                    phi[best : best + 1], areas[best : best + 1], res[ix], sat, w * ~test
                )
                loo += gain(phi[best] * a, test)[user]
        check(
            np.max(np.bincount(users, weights=w)) <= 1 + 1e-12
            and max(abs(total)) <= 12
            and max(abs(ext)) <= 12,
            "margins",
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
            False,
            float(min(shared)),
            float(loo),
        ]
        traces.append((decision, step.ravel()))
    return traces


def paired(bg, t, z, u, arrival, val, lag, stencil):
    args = (bg, t, z, u, arrival, val, lag, stencil)
    old = infer(*args)
    offset = offsets(bg, t, z, arrival, val, lag)
    if not offset.any():
        return old, old, offset
    new = [pair for pair in old if not offset[pair[0][0]]]
    new.extend(repair(*args, offset))
    return old, sorted(new, key=lambda pair: pair[0][0]), offset


def field(traces, bg):
    step = np.zeros_like(bg)
    for d, v in traces:
        if decide(d, "sparse"):
            step[d[0]] = v
    return step
