"""Descriptive paired effect of the code repair on the new cohort only."""

import csv
import math
from statistics import mean, stdev

from scipy.stats import t

from common import HERE, check, read

base = HERE / "entrant"
with (base / "results/worlds.csv").open(encoding="utf8") as f:
    data = {
        (r["case"], r["method"], r["region"], int(r["seed"])): r
        for r in csv.DictReader(f)
        if r["clock"] == "live"
    }

seeds = read(base / "transport_design.json")["fresh"]


def values(c, m, metric, area="local"):
    v = [data[c, m, area, s][metric] for s in seeds]
    return [float(x) if x else None for x in v]


def summarize():
    for c, metric, suffix, area in (
        ("hidden_clean", "first", "_alarm", "local"),
        ("hidden_clean", "recall", "", "local"),
        ("small", "recall", "_alarm", "local"),
        ("cluster", "fp", "_alarm", "grid"),
        ("large_bias", "fp", "_alarm", "grid"),
        ("hidden_positive", "precision", "_alarm", "grid"),
        ("estimated_hidden", "rmse", "", "grid"),
        ("estimated_hidden", "recall", "_alarm", "local"),
    ):
        for ref in ["legacy_margin", "H" if c != "estimated_hidden" else "public_physics"]:
            if ref == "public_physics" and suffix:
                continue
            lhs, rhs = (values(c, m + suffix, metric, area) for m in ("margin", ref))
            d = [a - b for a, b in zip(lhs, rhs, strict=True) if a is not None and b is not None]
            check(len(d) == 12, "paired worlds")
            half = t.isf(0.025, 11) * stdev(d) / math.sqrt(12)
            yield [
                c,
                metric,
                area,
                "margin" + suffix,
                ref + suffix,
                len(d),
                mean(lhs),
                mean(rhs),
                mean(d),
                mean(d) - half,
                mean(d) + half,
                sum(x > 0 for x in d),
                sum(x < 0 for x in d),
                sum(x == 0 for x in d),
            ]


if __name__ == "__main__":
    import sys

    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "case metric area method reference n mean baseline difference low high positive negative ties".split()
    )
    w.writerows(summarize())
    onset = values("hidden_clean", "margin_alarm", "first")
    after = values("hidden_clean", "margin_alarm", "since_event")
    crossing = [a - b for a, b in zip(onset, after, strict=True)]
    for m in ("H_alarm", "legacy_margin_alarm"):
        check(
            crossing
            == [
                a - b
                for a, b in zip(
                    values("hidden_clean", m, "first"),
                    values("hidden_clean", m, "since_event"),
                    strict=True,
                )
            ],
            "inconsistent crossing",
        )
    print(
        "First truth crossing after injection, by seed",
        crossing,
        "mean",
        mean(crossing),
        file=sys.stderr,
    )
