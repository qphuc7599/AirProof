"""Negative-offset extension of the private sparse detector, with no simulator inputs."""

from common import check
import numpy as np
from adaptive_field import infer, fit, decide as sparse, evidence_peak
from entrant_field import entering
from followup_field import AGES, dictionary, propose, FOLDS


from negative_field import offsets, profile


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
    onset = -1
    seen = np.zeros(1000, bool)
    for now in np.flatnonzero(offset):
        if onset < 0 or not offset[max(0, now - 12) : now].any():
            onset = now
            before = np.arange(cuts[max(0, onset - 6)], cuts[onset + 1])
            seen = np.bincount(u[before[arrival[before] <= onset]], minlength=1000) > 0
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
        def gain(mu, mask, w=w, users=users, ix=ix, b=b, take=take, sat=sat):
            weight = w * mask
            check(np.max(np.bincount(users, weights=weight)) <= 1 + 1e-12, "conditional mass")
            _, loss0 = profile(np.zeros_like(w), res[ix], b[take], sat, weight, users)
            _, loss1 = profile(mu, res[ix], b[take], sat, weight, users)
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
        contradicted = np.zeros(len(local), bool)
        for user in outliers:
            remote = look[
                (u[look] == user)
                & (offset[t[look]] > 0)
                & ((abs(r[look] - i) > 5) | (abs(c[look] - j) > 5))
            ]
            if len(remote) and np.median(res[remote]) > -0.35 * offset[now]:
                mask = u[local] == user
                corrected[mask] = res[local[mask]]
                contradicted[mask] = True
        diff = expect - corrected
        recent = age <= 9
        significant = (expect >= 6) & recent
        # During a rising episode require dissent to persist under both
        # possible offsets, unless remote history excludes the shift.
        low = significant & (diff > 5.5) & (val[local] < 50)
        unexplained = expect - res[local] - b
        # If the model is decaying relative to the preceding fits, keep
        # the full corrected dissent rule. This rejects stale long-duration templates.
        declining = any(
            v[0][0] >= now - 5
            and amp < 0.76 * v[0][12]
            and duration >= 18
            and abs(y - v[0][13]) + abs(x - v[0][14]) <= 2
            for v in traces
        )
        bad = low & (declining | contradicted | (unexplained > 5.5))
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
        late = (t[ix] > onset) & (~seen[users])
        # External track from before the rise. Accept only when a temporal
        # contrast is observable, with at least one earlier outside location.
        mobile = np.zeros(1000, bool)
        for user, history in tracks.items():
            before = history[(t[history] < onset) & (t[history] >= onset - 24)]
            outside = (
                (r[before] < y) | (r[before] >= y + h) | (c[before] < x) | (c[before] >= x + width)
            )
            mobile[user] = np.any(outside & (np.abs(res[before]) < 4))
        ext = gain(
            fitted, informative & (~inside | ent[users] | late | (mobile[users] & (t[ix] >= onset)))
        )
        # The coalition and broad bias need not start together. Estimate
        # the local rise separately from raw spatial evidence. Retain an
        # earlier onset for nearby peaks if the location estimate moves.
        nearby_start = [
            v[0][26]
            for v in traces
            if now - v[0][0] <= 6 and abs(y - v[0][13]) + abs(x - v[0][14]) <= 5
        ]
        rise = min(nearby_start) if nearby_start else max(0, now - int(duration) + 1)
        # Require a raw positive from a track outside the onset visibility set
        # for a newly admitted alarm. No attacker identities are known.
        independent = (
            (~seen[u[local]]) & (t[local] >= onset) & (res[local] > 6) & (expect >= 4) & recent
        )
        if abs(rise - onset) > 3:
            visible = np.arange(cuts[max(0, rise - 8)], cuts[min(now, rise + 2) + 1])
            previous = (
                np.bincount(u[visible[arrival[visible] <= min(now, rise + 2)]], minlength=1000) > 0
            )
            independent &= ~previous[u[local]]
        available = int(np.unique(u[local][independent]).size)
        # Concentration change over the most recent period. A template
        # fitted on older strong evidence should not predict sustained
        # high exposure when new data support only a declining tail.
        factor = 1.0
        core = (expect >= 8) & (age <= 3)
        if core.any() and duration >= 18:
            ratio = np.median((corrected[core] + 2) / (expect[core] + 2))
            if ratio < 0.85:
                factor = max(0.0, ratio)
                step *= factor
        aa = np.flatnonzero(recent & (corrected > 8) & (expect > 4))
        bb = np.flatnonzero(
            recent & (abs(corrected) < 3.5) & (expect > 4) & (expect - res[local] - b > 3.5)
        )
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
        if h * width <= 12 or min(cross) < 4:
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
        decision.extend([available, int(onset), int(declining), float(factor), int(rise)])
        traces.append((decision, step.ravel(), available))
    return traces


def paired(bg, t, z, u, arrival, val, lag, stencil):
    args = (bg, t, z, u, arrival, val, lag, stencil)
    old = infer(*args)
    offset = offsets(bg, t, z, arrival, val, lag)
    if not offset.any():
        return old, old, offset
    new = [pair for pair in old if not offset[pair[0][0]]]
    for d, h, _ in repair(*args, offset):
        new.append((d, h))
    return old, sorted(new, key=lambda pair: pair[0][0]), offset


def decide(d, mode="sparse"):
    if len(d) == 22:
        return sparse(d, mode)
    if d[22] < 1:
        return False
    if sparse(d[:22], "sparse"):
        return True
    return (
        not d[24]
        and d[10] > 12
        and d[20] >= 4
        and d[21] > 36
        and d[16] >= 45
        and d[3] > 36
        and d[17] >= 25
        and d[6] >= 2
        and d[7] >= 2
        and d[8] <= 3
        and d[5] == 0
        and d[4] <= d[6] // 10
        and not d[18]
    )


def field(traces, bg):
    step = np.zeros_like(bg)
    for d, v in traces:
        if decide(d):
            step[d[0]] = v
    return step
