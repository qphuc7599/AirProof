"""World scoring, no labels exported to estimators."""

from common import check
import hashlib
import numpy as np


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def score(truth, pred, threshold):
    check(
        truth.shape == pred.shape
        and truth.size
        and np.isfinite(pred).all()
        and np.isfinite(truth).all(),
        "invalid support",
    )
    pos = truth >= threshold
    high = pred >= threshold
    events = int(pos.sum())
    neg = int(truth.size - events)
    tp = int((pos & high).sum())
    fp = int((~pos & high).sum())
    sse = float(np.sum((truth - pred) ** 2))
    return dict(
        n=int(truth.size),
        sse=sse,
        rmse=float(np.sqrt(sse / truth.size)),
        events=events,
        tp=tp,
        fp=fp,
        recall=tp / events if events else None,
        fpr=fp / neg if neg else None,
        threshold=threshold,
        prediction=digest(pred),
    )


def evaluate(truth, pair, local=None):
    check(truth.shape == (672, 1024), "dimensions")
    threshold = float(np.quantile(truth[:48], 0.95))
    rows = {}
    for k, p in zip(("live", "reconstructed"), pair, strict=True):
        target = truth[48:]
        p = p[:624]
        r = score(target, p, threshold)
        if local is not None:
            mask = local[48:]
            r["local"] = score(target[mask], p[mask], threshold)
            r["outside"] = score(target[~mask], p[~mask], threshold)
        rows[k] = r
    return rows
