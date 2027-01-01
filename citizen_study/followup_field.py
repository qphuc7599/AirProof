"""Causal robust source inference on already accepted AirProof evidence."""

from dataclasses import dataclass
from functools import lru_cache
from common import check
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.special import log_ndtr

SHAPES = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (2, 3), (3, 2), (3, 5), (5, 3), (3, 6), (6, 3))
AGES = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 32])
FOLDS = np.random.default_rng(91551).permutation(1000) % 2


@dataclass(frozen=True)
class Rules:
    scan: float = 10.0
    cross: float = 8.0
    external: float = 4.0
    b: int = 1
    strict_witnesses: bool = False


@lru_cache(maxsize=32)
def dictionary(multiscale, stencil=(0.612, 0.072)):
    center, neighbor = stencil
    shapes = SHAPES if multiscale else SHAPES[2:5]
    state = np.zeros((len(shapes), 49, 49))
    injection = state.copy()
    for k, (height, width) in enumerate(shapes):
        injection[k, 24 : 24 + height, 24 : 24 + width] = 1.0
    bank = [state]
    for _ in range(32):
        state = (
            center * state
            + neighbor
            * (
                np.roll(state, 1, 1)
                + np.roll(state, -1, 1)
                + np.roll(state, 1, 2)
                + np.roll(state, -1, 2)
            )
            + injection
        )
        bank.append(state)
    return shapes, np.stack(bank, axis=1)


def censored_loss(mean, observed, censor):
    """Bounded-score Huber and right censoring for signals at the 50-unit ceiling."""
    delta = 4.0
    err = np.abs(mean - observed)
    base = 0.5 * np.minimum(err, delta) ** 2 + delta * np.maximum(err - delta, 0)
    if not censor.any():
        return base
    # Exact Gaussian survival loss in the central range, tangent continuation
    # in its lower tail to bound the score. Same 2-unit noise as the replay.
    z = (mean[..., censor] - observed[censor]) / 2.0
    tail = -2.0
    slope = np.exp(-0.5 * tail**2 - 0.5 * np.log(2 * np.pi) - log_ndtr(tail))
    base[..., censor] = 4 * (-log_ndtr(np.maximum(z, tail)) + slope * np.maximum(tail - z, 0))
    return base


def patch_scan(signal, loc, age, uid, width):
    # At most one contribution per credential per query. Cap the score,
    # then scan overlapping windows over the grid including edge cells.
    order = np.flatnonzero(signal > 0)[::-1]
    take = order[np.unique(uid[order], return_index=True)[1]]
    weight = np.clip(signal[take], 0, 11) * (0.86 ** age[take])
    sums = np.bincount(loc[take], weights=weight, minlength=1024).reshape(32, 32)
    return uniform_filter(sums, size=width, mode="constant") * width**2


def propose(anchor, row, col, age, multi, stencil):
    shapes, bank = dictionary(multi, stencil)
    i, j = divmod(anchor, 32)
    # Cover each anchor with candidate sources. Exact translation inside the
    # padded template, with a bounded neighborhood near the selected anchor.
    boxes = np.array(
        [
            (k, y, x)
            for k, (h, w) in enumerate(shapes)
            for y in range(max(0, i - h + 1), min(i + 1, 33 - h))
            for x in range(max(0, j - w + 1), min(j + 1, 33 - w))
        ]
    )
    k, y, x = boxes.T
    offsets_r = row[None, :] - y[:, None] + 24
    offsets_c = col[None, :] - x[:, None] + 24
    phi = bank[
        k[:, None, None],
        np.maximum(0, AGES[None, :, None] - age),
        offsets_r[:, None, :],
        offsets_c[:, None, :],
    ].reshape(-1, len(row))
    area = np.array([h * w for h, w in shapes])[k]
    return boxes, phi, np.repeat(area, len(AGES))


def estimate_candidate(phi, area, residual, censor, weight):
    """Rank finite templates by robust improvement over zero local source."""
    square = phi * phi
    amp = np.clip((phi @ (weight * residual)) / (square @ weight + 1.0), 0, 8)
    for _ in range(2):
        err = phi * amp[:, None] - residual
        adapt = weight * np.minimum(1.0, 4 / np.maximum(np.abs(err), 1e-9))
        adapt *= ~(censor & (err > 0))
        amp = np.clip((phi * (adapt * residual)).sum(1) / ((square * adapt).sum(1) + 0.6), 0, 8)
    gain = censored_loss(np.zeros_like(residual), residual, censor) - censored_loss(
        phi * amp[:, None], residual, censor
    )
    rank = gain @ weight - 0.25 * amp**2 - 0.16 * area * amp
    best = int(rank.argmax())
    return best, amp[best], gain[best], rank[best]


def credential_score(gain, weight, uid, mask):
    score = np.bincount(uid, weights=gain * weight * mask, minlength=1000)
    return np.clip(score, -12, 12)


def margin(scores, limit):
    """Stability for a fixed proposal and unchanged scores of other users."""
    return float(scores.sum()) - 24 * limit


def infer(
    background,
    t,
    loc,
    uid,
    arrival,
    values,
    lag,
    rules=Rules(),
    stages=(1, 2, 3, 4, 5),
    stencil=(0.612, 0.072),
):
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
    groups = [(False, False, [1]), (True, False, [2]), (True, True, [3, 4, 5])]
    for now in range(n):
        recent = np.arange(by_time[max(0, now - 7)], by_time[now + 1])
        recent = recent[arrival[recent] <= now + lag]
        if not len(recent):
            continue
        for censored, multi, group in groups:
            if not set(group).intersection(stages):
                continue
            evidence = residual[recent] - 3.5
            if censored:
                at_limit = values[recent] >= 50
                # Actual surprise of clipping under the background.
                surprise = np.minimum(-log_ndtr((background[t[recent], loc[recent]] - 50) / 2), 15)
                evidence = np.where(at_limit, np.maximum(evidence, surprise - 3.5), evidence)
            scan = patch_scan(evidence, loc[recent], now - t[recent], uid[recent], 3)
            if multi:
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
            for user in np.unique(users):
                past = by_user[start_user[user] : start_user[user + 1]]
                outside = (np.abs(row[past] - i) > 4) | (np.abs(col[past] - j) > 4)
                past = past[
                    (t[past] < now) & (t[past] >= now - 72) & (arrival[past] <= now + lag) & outside
                ][-9:]
                if len(past) >= 3:
                    bias = np.median(residual[past])
                    if abs(bias) > 5:
                        offset[user] = np.clip(bias, -24, 24)
            obs = residual[selected] - offset[users]
            censor = (values[selected] >= 50) if censored else np.zeros(len(selected), bool)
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
                amp
                * bank[k, age, np.clip(24 + xy[:, None] - y, 0, 48), np.clip(24 + xy - x, 0, 48)],
                0,
                36,
            )
            response[(np.abs(xy[:, None] - y) > 18) | (np.abs(xy - x) > 18)] = 0.0
            folds = FOLDS[users]
            cross = []
            for fold in (0, 1):
                training = folds == fold
                _, _, improvement, _ = estimate_candidate(
                    phi, area, obs, censor, weights * training
                )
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
            first = np.full(1000, n, dtype=int)
            np.minimum.at(first, uid[local], t[local])
            entrant = (first[users] >= now - age + 2) & informative
            witnesses = informative & (halo | entrant)
            if rules.strict_witnesses:
                # An entrant needs an observed prior location outside this
                # candidate's core, recorded before the inferred onset.
                predates = np.zeros(1000, dtype=bool)
                old_local = local[
                    (t[local] < now - age + 1)
                    & (
                        (row[local] < y)
                        | (row[local] >= y + h)
                        | (col[local] < x)
                        | (col[local] >= x + w)
                    )
                ]
                predates[uid[old_local]] = True
                witnesses = informative & (halo | (entrant & predates[users]))
            validation = credential_score(gain, weights, users, witnesses)
            total = credential_score(gain, weights, users, informative)
            common = min(cross) >= rules.cross and total.sum() > 12
            external = validation.sum() >= rules.external and np.count_nonzero(validation > 0) >= 2
            verified = common and external
            stable = verified and margin(total, rules.b) > 12
            if rules.strict_witnesses:
                stable = stable and margin(validation, rules.b) >= rules.external
            for stage in group:
                passes = common if stage <= 3 else verified if stage == 4 else stable
                if stage in stages and passes:
                    out[stage - 1, now] = response.ravel()
            if 5 in group:
                history.append(
                    [
                        int(now),
                        int(anchor),
                        float(scan.flat[anchor]),
                        float(min(cross)),
                        float(validation.sum()),
                        float(total.sum()),
                        bool(verified),
                        bool(stable),
                    ]
                )
    return out, history
