"""Descriptive contrasts. Do not use these to override preregistered outcomes."""

import csv
from common import HERE, check, save, identity, read
from statistics import mean
from event_report import interval, table

base = HERE / "event/results"
extra = HERE / "event_descriptive"


def describe():
    with (base / "worlds.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    by_key = {(r["case"], r["clock"], r["region"], r["method"], int(r["seed"])): r for r in rows}
    seeds = sorted({int(r["seed"]) for r in rows})
    check(len(seeds) == 12, "worlds")
    combined = []
    for mode in ("clean", "negative", "positive"):
        for clock in ("live", "reconstructed"):
            for method in ("F_alarm", "G_alarm", "H_alarm", "F_new", "G_new", "H_new"):
                tp = []
                fp = []
                for seed in seeds:
                    a, b = (
                        by_key[(src + "_" + mode, clock, "grid", method, seed)]
                        for src in ("hidden", "absent")
                    )
                    tp.append(int(a["tp"]) + int(b["tp"]))
                    fp.append(int(a["fp"]) + int(b["fp"]))
                denom = sum(tp) + sum(fp)
                combined.append(
                    dict(
                        mode=mode,
                        clock=clock,
                        method=method,
                        tp=sum(tp),
                        fp=sum(fp),
                        pooled_precision=sum(tp) / denom if denom else None,
                        **interval([x / (x + y) for x, y in zip(tp, fp) if x + y]),
                    )
                )
    extra.mkdir(exist_ok=True)
    table(extra / "balanced.csv", combined)
    pairs = []
    for case in sorted({r["case"] for r in rows}):
        for clock in ("live", "reconstructed"):
            for region in ("local", "grid"):
                for left, right in [
                    ("H", "AP"),
                    ("H", "G"),
                    ("H_alarm", "F_alarm"),
                    ("H_alarm", "G_alarm"),
                    ("H_physics", "prior"),
                    ("H_physics", "G_physics"),
                ]:
                    if any((case, clock, region, m, seeds[0]) not in by_key for m in (left, right)):
                        continue
                    for metric in ("rmse", "recall", "precision", "fp", "tp", "fpr"):
                        diff = []
                        av = []
                        bv = []
                        for seed in seeds:
                            a, b = [
                                by_key[(case, clock, region, m, seed)][metric]
                                for m in (left, right)
                            ]
                            if a and b:
                                av.append(float(a))
                                bv.append(float(b))
                                diff.append(float(a) - float(b))
                        if diff:
                            pairs.append(
                                dict(
                                    case=case,
                                    clock=clock,
                                    region=region,
                                    contrast=left + "-" + right,
                                    metric=metric,
                                    left=mean(av),
                                    right=mean(bv),
                                    **interval(diff),
                                )
                            )
    table(extra / "contrasts.csv", pairs)
    files = identity(
        [
            base / "worlds.csv",
            extra / "balanced.csv",
            extra / "contrasts.csv",
            HERE / "event_describe.py",
        ]
    )
    if (extra / "hashes.json").exists():
        check(read(extra / "hashes.json") == files, "descriptive checksums")
    else:
        save(extra / "hashes.json", files)


if __name__ == "__main__":
    describe()
