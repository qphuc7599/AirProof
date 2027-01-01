"""Strict witness correction. The candidate, scan and score functions are frozen."""

from common import check

import numpy as np
from followup_field import (
    AGES,
    FOLDS,
    credential_score,
    dictionary,
    estimate_candidate,
    log_ndtr,
    margin,
    patch_scan,
    propose,
)


def entering(t, row, col, visible, onset, y, x, h, w):
    """Indices are chronological, within the past 72 hours and available as of scoring."""
    accepted = np.zeros(1000, dtype=bool)
    for user, ids in visible.items():
        split = np.searchsorted(t[ids], onset)
        if not split or split == len(ids):
            continue
        track = ids[split - 1 :]
        inside = (row[track] >= y) & (row[track] < y + h) & (col[track] >= x) & (col[track] < x + w)
        if inside[0]:
            continue
        first = np.flatnonzero(inside[1:])
        if len(first) and t[track[1 + first[0]]] > onset:
            accepted[user] = True
    return accepted


def decisions(common, total, validation, rules):
    verified = bool(
        common and validation.sum() >= rules.external and np.count_nonzero(validation > 0) >= 2
    )
    stable = bool(
        verified and margin(total, rules.b) > 12 and margin(validation, rules.b) >= rules.external
    )
    return verified, stable


def infer(
    background,
    t,
    loc,
    uid,
    arrival,
    values,
    lag,
    rules,
    stencil=(0.612, 0.072),
):
    check(rules.strict_witnesses, "requires strict witness design")
    n = len(background)
    check(
        0 <= lag <= 6
        and background.shape == (n, 1024)
        and t.shape == loc.shape == uid.shape == arrival.shape == values.shape
        and np.unique(t * 1000 + uid).size == len(t)
        and (
            (0 <= t)
            & (t < n)
            & (arrival >= t)
            & (arrival <= t + 6)
            & (uid >= 0)
            & (uid < 1000)
            & (loc >= 0)
            & (loc < 1024)
        ).all()
        and np.isfinite(values).all()
        and np.isfinite(background).all(),
        "evidence",
    )
    order = np.argsort(t, kind="stable")
    t, loc, uid, arrival, values = (v[order] for v in (t, loc, uid, arrival, values))
    row, col = loc // 32, loc % 32
    residual = values - background[t, loc]
    by_time = t.searchsorted(np.arange(n + 1))
    by_user = np.argsort(uid, kind="stable")
    start_user = np.searchsorted(uid[by_user], np.arange(1001))
    out = np.zeros((5, n, 1024))
    history = []
    xy = np.arange(32)
    multi = True
    for now in range(n):
        recent = np.arange(by_time[max(0, now - 7)], by_time[now + 1])
        recent = recent[arrival[recent] <= now + lag]
        if not len(recent):
            continue
        evidence = residual[recent] - 3.5
        at_limit = values[recent] >= 50
        # Actual surprise of clipping under the background.
        surprise = np.minimum(-log_ndtr((background[t[recent], loc[recent]] - 50) / 2), 15)
        evidence = np.where(at_limit, np.maximum(evidence, surprise - 3.5), evidence)
        scan = patch_scan(evidence, loc[recent], now - t[recent], uid[recent], 3)
        scan = np.maximum(
            scan, 0.77 * patch_scan(evidence, loc[recent], now - t[recent], uid[recent], 5)
        )
        anchor = int(scan.argmax())
        if scan.flat[anchor] < rules.scan:
            continue
        i, j = divmod(anchor, 32)
        local = np.arange(by_time[max(0, now - 17)], by_time[now + 1])
        local = local[
            (arrival[local] <= now + lag)
            & (np.abs(row[local] - i) <= 5)
            & (np.abs(col[local] - j) <= 5)
        ]
        # Latest two acquisitions for each credential in this window.
        back = local[::-1]
        take = np.unique(uid[back], return_index=True)[1]
        remainder = np.delete(back, take)
        second = np.unique(uid[remainder], return_index=True)[1]
        selected = np.sort(np.r_[back[take], remainder[second]])
        users = uid[selected]
        if np.unique(users).size < 2:
            continue
        weights = 1 / np.bincount(users)[users]
        offset = np.zeros(1000)
        visible = {}
        for user in np.unique(users):
            past = by_user[start_user[user] : start_user[user + 1]]
            past = past[(t[past] <= now) & (t[past] >= now - 72) & (arrival[past] <= now + lag)]
            visible[user] = past
            outside = (np.abs(row[past] - i) > 4) | (np.abs(col[past] - j) > 4)
            past = past[
                (t[past] < now) & (t[past] >= now - 72) & (arrival[past] <= now + lag) & outside
            ][-9:]
            if len(past) >= 3:
                bias = np.median(residual[past])
                if abs(bias) > 5:
                    offset[user] = np.clip(bias, -24, 24)
        obs = residual[selected] - offset[users]
        censor = values[selected] >= 50
        boxes, phi, area = propose(
            anchor, row[selected], col[selected], now - t[selected], multi, stencil
        )
        best, amp, gain, rank = estimate_candidate(phi, area, obs, censor, weights)
        if rank < 10:
            continue
        k, y, x = boxes[best // len(AGES)]
        age = AGES[best % len(AGES)]
        shapes, bank = dictionary(multi, stencil)
        response = np.clip(
            amp * bank[k, age, np.clip(24 + xy[:, None] - y, 0, 48), np.clip(24 + xy - x, 0, 48)],
            0,
            36,
        )
        response[(np.abs(xy[:, None] - y) > 18) | (np.abs(xy - x) > 18)] = 0.0
        folds = FOLDS[users]
        cross = []
        for fold in (0, 1):
            training = folds == fold
            _, _, improvement, _ = estimate_candidate(phi, area, obs, censor, weights * training)
            cross.append(credential_score(improvement, weights, users, ~training).sum())
        # Validate with all credible measurements, including negative
        # evidence. Coordinates/onset are inferred, not ground truth.
        fitted = phi[best] * amp
        h, w = shapes[k]
        inside = (
            (row[selected] >= y)
            & (row[selected] < y + h)
            & (col[selected] >= x)
            & (col[selected] < x + w)
        )
        informative = fitted >= 1.5
        halo = ~inside & informative

        onset = now - age + 1
        eligible = {u: visible[u] for u in np.unique(users[inside & informative])}
        entrants = entering(t, row, col, eligible, onset, y, x, h, w)
        additional = inside & informative & entrants[users]
        total = credential_score(gain, weights, users, informative)
        common = min(cross) >= rules.cross and total.sum() > 12
        legacy = credential_score(gain, weights, users, halo)
        current = credential_score(gain, weights, users, halo | additional)
        old_w, old_m = decisions(common, total, legacy, rules)
        new_w, new_m = decisions(common, total, current, rules)
        for idx, accepted in enumerate((old_w, old_m, common, new_w, new_m)):
            if accepted:
                out[idx, now] = response.ravel()
        history.append(
            [
                int(now),
                int(anchor),
                float(scan.flat[anchor]),
                float(min(cross)),
                float(current.sum()),
                float(total.sum()),
                new_w,
                new_m,
                float(legacy.sum()),
                old_w,
                old_m,
                int(np.unique(users[additional]).size),
            ]
        )
    return out, history
