"""Fixed world-level tests and complete descriptive export."""

from common import read, save, check, sha, ROOT
from event_run import out, cases, et, inp, lock
from collections import defaultdict
import math, csv
from statistics import mean, stdev
from scipy.stats import t as student, binomtest


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def interval(values):
    v = [x for x in values if x is not None]
    n = len(v)
    m = mean(v) if v else None
    half = student.isf(0.025, n - 1) * stdev(v) / math.sqrt(n) if n > 1 else None
    return dict(
        n_world=n, mean=m, low=m - half if n > 1 else None, high=m + half if n > 1 else None
    )


def sign(values):
    v = [x for x in values if x != 0]
    wins = sum(x > 0 for x in v)
    return dict(
        **interval(values),
        wins=wins,
        nonzero=len(v),
        p=binomtest(wins, len(v), 0.5, alternative="greater").pvalue if v else 1.0,
    )


def ratio(x, y):
    return x / y if y else None


def summarize():
    token = lock()
    for folder in [inp.dest, et.folder, out]:
        for p, digest in read(folder / "manifest.json")["files"].items():
            check(sha(ROOT / p) == digest, "source change " + p)
    rows = []
    groups = defaultdict(list)
    flags = []
    names = ["tp", "fp", "hours", "recall", "precision", "fpr", "rmse", "first", "since_event"]
    for s in et.fresh:
        meta = read(et.folder / f"{s}.json")
        check(meta["lock"] == sha(et.folder / "manifest.json"), "transport")
        for case in cases:
            d = read(out / case / f"{s}.json")
            check(
                (d["lock"], d["case"], d["seed"]) == (token, case, s)
                and d["selection"] == meta["selected_hash"]
                and d["trace"] == meta["trace"],
                "lock",
            )
            if case in cases[:6]:
                p = inp.path(s, *case.split("_"))[0]
                check(sha(p) == d["core"], "AP dependency")
                core = read(p)
                check(
                    core["peak"] <= 8 + 1e-9 and core["diagnostics"]["used"] == meta["used"], "cap"
                )
                if core["diagnostics"]["failure_rate"]:
                    flags.append([s, case, core["diagnostics"]["failure_rate"]])
            for clock in ("live", "reconstructed"):
                arm = d["clocks"][clock]["metrics"]
                check(len(arm) == (13 if case in cases[:6] else 5), "arm matrix")
                for method, mm in arm.items():
                    for region in ("grid", "local"):
                        r = mm[region].copy()
                        n, p, tp, fp = [r[k] for k in ("n", "events", "tp", "fp")]
                        check(0 <= tp <= p <= n and 0 <= fp <= n - p, "counts")
                        if region == "grid":
                            check(n == 638976, "grid")
                        elif case in cases[:6]:
                            check(n == 384, "footprint")
                        r.update(
                            recall=ratio(tp, p),
                            precision=ratio(tp, tp + fp),
                            fpr=ratio(fp, n - p),
                            rmse=math.sqrt(r["sse"] / n) if r["sse"] is not None else None,
                        )
                        for k in ("first", "since_event"):
                            if r[k] is not None and clock == "reconstructed":
                                r[k] += 6
                        row = dict(
                            seed=s, case=case, clock=clock, region=region, method=method, **r
                        )
                        rows.append(row)
                        groups[case, clock, region, method].append(row)
    check(len(rows) == 12 * 6 * (13 + 5) * 4, "matrix")
    summaries = []
    for key, rs in groups.items():
        check([r["seed"] for r in rs] == et.fresh, "pairing")
        for name in names:
            summaries.append(
                dict(
                    zip(["case", "clock", "region", "method"], key),
                    metric=name,
                    **interval([r[name] for r in rs]),
                    **{k: sum(x[k] for x in rs) for k in ("events", "tp", "fp")},
                )
            )
    table(out / "worlds.csv", rows)
    table(out / "summary.csv", summaries)

    def v(case, method, metric, scope="local"):
        return [r[metric] for r in groups[case, "live", scope, method]]

    paired = []
    added = {}
    for case in cases[:6]:
        for s, x, y, f, g in zip(
            et.fresh,
            *[
                groups[case, "live", r, m]
                for r, m in [
                    ("local", "H"),
                    ("local", "AP"),
                    ("grid", "H_alarm"),
                    ("grid", "F_alarm"),
                ]
            ],
            strict=True,
        ):
            paired.append(
                dict(
                    seed=s,
                    case=case,
                    recall_gain=None if x["recall"] is None else x["recall"] - y["recall"],
                    rmse_change=x["rmse"] - y["rmse"],
                    avoided_fp=g["fp"] - f["fp"],
                )
            )
        if case.startswith("absent"):
            diff = [
                a - b for a, b in zip(v(case, "H", "fpr", "grid"), v(case, "AP", "fpr", "grid"))
            ]
            added[case] = dict(
                **interval(diff),
                upper95=mean(diff) + student.isf(0.05, 11) * stdev(diff) / math.sqrt(12),
            )
    table(out / "paired.csv", paired)
    clean = "hidden_clean"
    gains = [r["recall_gain"] for r in paired if r["case"] == clean]
    gain = sign(gains) if None not in gains else dict(p=1.0, invalid="no positives")
    fp = sign([r["avoided_fp"] for r in paired if r["case"] == "absent_positive"])
    clean_ratio = mean(v("absent_clean", "H", "rmse", "grid")) / mean(
        v("absent_clean", "AP", "rmse", "grid")
    )
    local_ratio = mean(v(clean, "H", "rmse")) / mean(v(clean, "AP", "rmse"))
    measures = dict(
        field_recall=interval(v(clean, "H", "recall")),
        alarm_recall=interval(v(clean, "H_alarm", "recall")),
        precision=interval(v(clean, "H_alarm", "precision")),
        attack_precision=interval(v("absent_positive", "H_alarm", "precision", "grid")),
        delay=interval(v(clean, "H_alarm", "first")),
    )
    tests = {
        k: (
            bool(r["mean"] <= 3 if k == "delay" else r["mean"] >= goal)
            if (r := measures[k])["n_world"] == 12
            else None
        )
        for k, goal in dict(
            field_recall=0.70, alarm_recall=0.75, precision=0.9, attack_precision=0.7, delay=3
        ).items()
    }
    tests.update(
        local_rmse=local_ratio <= 0.70,
        clean_rmse=clean_ratio <= 1.05,
        fpr=bool(all(d["upper95"] < 0.002 for d in added.values())),
        signs=bool(gain["p"] < 0.05 and fp["p"] < 0.05),
        core_complete=not flags,
    )
    save(
        out / "primary.json",
        dict(
            gain=gain,
            avoided_fp=fp,
            criteria=tests,
            measures=measures,
            clean_ratio=clean_ratio,
            local_ratio=local_ratio,
            added_fpr=added,
            solver_flags=flags,
            overall=all(tests.values()),
            worlds=len(et.fresh),
            jobs=len(et.fresh) * len(cases),
        ),
    )
    print(tests)


if __name__ == "__main__":
    summarize()
