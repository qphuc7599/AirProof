"""Descriptive, paired first-versus-corroborated rule on the second sample only."""

from common import HERE, read, check
from analysis import interval, table
from collections import defaultdict

base = HERE / "extension/confirmation"


def summarize():
    groups = defaultdict(list)
    rows = []
    for seed in read(base / "design.json")["fresh"]:
        for src in ("absent", "hidden"):
            for mode in ("clean", "negative", "positive"):
                r = read(base / "hidden" / src / mode / f"{seed}.json")
                for clock, v in r["detections"].items():
                    for scope in ("global_grid", "footprint"):
                        for action in ("alarm", "union"):
                            a = v["first_" + action][scope]
                            b = v[action][scope]
                            check(
                                a["n"] == b["n"]
                                and a["events"] == b["events"]
                                and a["tp"] >= b["tp"]
                                and a["fp"] >= b["fp"],
                                "not nested",
                            )
                            for metric in ("tp", "fp", "recall", "fpr", "precision"):
                                left, right = a[metric], b[metric]
                                delta = right - left if None not in (left, right) else None
                                rows.append(
                                    dict(
                                        seed=seed,
                                        source=src,
                                        mode=mode,
                                        clock=clock,
                                        scope=scope,
                                        action=action,
                                        metric=metric,
                                        first=left,
                                        confirmed=right,
                                        delta=delta,
                                    )
                                )
                                groups[src, mode, clock, scope, action, metric].append(
                                    (left, right, delta)
                                )
    summary = []
    for (src, mode, clock, scope, action, metric), vs in groups.items():
        summary.append(
            dict(
                source=src,
                mode=mode,
                clock=clock,
                scope=scope,
                action=action,
                metric=metric,
                first=interval([x[0] for x in vs])["mean"],
                confirmed=interval([x[1] for x in vs])["mean"],
                **interval([x[2] for x in vs]),
            )
        )
    table(base / "rule_pairs.csv", rows)
    table(base / "rule_contrasts.csv", summary)


if __name__ == "__main__":
    summarize()
