"""Internal-only, bounded evidence votes. Never consumes truth, event labels or source masks."""

import numpy as np
from common import check


def confirm(public, items, arrivals):
    steps, cells = public.shape
    check(cells == 1024 and np.isfinite(public).all(), "public")
    by_time = [[] for _ in range(steps + 6)]
    seen = set()
    for r in items:
        t = r.epoch
        a = arrivals[r.nullifier]
        check(
            r.source_class == "citizen"
            and 0 <= t < steps
            and t <= a <= t + 6
            and 0 <= r.cell < 1024,
            "invalid time or cell",
        )
        check(r.nullifier not in seen and np.isfinite(r.value), "duplicate or missing")
        seen.add(r.nullifier)
        by_time[a].append((t, r.cell, r.user_id, r.value))
    hood = [
        [
            (x * 32 + y, abs(x - i) <= 1 and abs(y - j) <= 1)
            for x in range(max(0, i - 2), min(i + 3, 32))
            for y in range(max(0, j - 2), min(j + 3, 32))
        ]
        for i in range(32)
        for j in range(32)
    ]
    bins = [[] for _ in range(steps)]
    alerts = np.zeros((2, steps, cells), bool)
    support = np.zeros_like(alerts)
    for a, batch in enumerate(by_time):
        for t, c, uid, value in batch:
            bins[t].append((c, uid, value - public[t, c]))
        for clock, t in enumerate((a, a - 6)):
            if not 0 <= t < steps:
                continue
            voters = [{} for _ in range(cells)]
            for i in range(max(0, t - 5), t + 1):
                for c, uid, high in bins[i]:
                    for z, near in hood[c]:
                        voters[z][uid] = (
                            (c, near, high > 8.0 + 2.5 * 2.9206699254713433) if high > 8.0 else None
                        )
            for z, group in enumerate(voters):
                n = len(group)
                if n < 3:
                    continue
                support[clock, t, z] = True
                positives = [v for v in group.values() if v is not None]
                k = len(positives)
                if (
                    k >= 3
                    and 2 * k > n
                    and len({v[0] for v in positives}) >= 2
                    and any(v[1] for v in positives)
                    and sum(v[2] for v in positives) >= 2
                ):
                    alerts[clock, t, z] = True
        if a >= 11:
            bins[a - 11].clear()
    return alerts, support
