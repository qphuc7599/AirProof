"""Independent consistency checks on stored historical values and confidence intervals."""

from common import ROOT, H, HERE, sha, check, read, save
import csv, statistics, math
from scipy.stats import t, ttest_1samp
from collections import defaultdict


def audit_history():
    p = ROOT / "reports/v5/stress_export"
    check(
        sha(p / "all_points.csv") == read(p / "manifest.json")["outputs"]["all_points.csv"],
        "historical stress checksum",
    )
    targets = {
        "bandwidth_512": [1.7865, 1.7491, 1.8268, 1.7542],
        "baseline": [1.6072, 1.5970, 1.6739, 1.5911],
        "bandwidth_2048": [1.5243, 1.4928, 1.5564, 1.4966],
    }
    rows = list(csv.DictReader((p / "all_points.csv").open()))
    result = {}
    for case, expected in targets.items():
        group = sorted(
            [
                r
                for r in rows
                if r["case"] == case and r["method"] == "AP" and r["clock"] == "reconstructed"
            ],
            key=lambda r: r["seed"],
        )
        check([round(float(r["rmse"]), 4) for r in group] == expected, "S6 table")
        result[case] = {
            k: statistics.mean(float(r[k]) for r in group) for k in ["rmse", "raw_delivery"]
        }
    hist = []
    for seed in read(HERE / "protocol.json")["joint_seeds"]:
        r = read(H / "jobs" / str(seed) / "severe_clean" / "result.json")
        hist.append({m["method"]: m["rmse"] for m in r["method_rows"]})
    means = {k: statistics.mean(r[k] for r in hist) for k in hist[0]}
    check(
        round(means["AP_SHARED_CORE"], 4) == 1.8091 and round(means["PUBLIC"], 4) == 2.1044,
        "joint paper",
    )
    save(
        HERE / "evidence/history_check.json",
        dict(joint=means, stress=result, bound=0.35 / math.sqrt(1 - 0.9**2)),
    )
    print(result, means)


def audit(stage):
    p = HERE / "evidence" / ("S3_corrected" if stage == "S3" else stage)
    for k, v in read(p / "checksums.json").items():
        check(sha(ROOT / k) == v, k)

    def load(k):
        return list(csv.DictReader((p / (k + ".csv")).open()))

    def key(r):
        return tuple(r[k] for k in ("condition", "cell", "clock", "scope"))

    def verify(x, r):
        check(int(r["n"]) == len(x), "n")
        if x:
            avg = statistics.mean(x)
            check(abs(avg - float(r["mean"])) < 1e-10, "mean")
            if len(x) > 1:
                half = t.isf(0.025, len(x) - 1) * statistics.stdev(x) / math.sqrt(len(x))
                check(
                    abs(avg - half - float(r["low"])) < 1e-10
                    and abs(avg + half - float(r["high"])) < 1e-10,
                    "interval",
                )

    W = load("worlds")
    m = {(*key(r), r["arm"], r["seed"]): r for r in W}
    check(len(W) == len(m) == dict(S1=192, S2=1344, S3=120)[stage], "rows")
    for r in load("summary"):
        sub = [a for a in W if key(a) == key(r) and a["arm"] == r["arm"]]
        for k in ["tp", "fp", "events"]:
            check(sum(int(a[k]) for a in sub) == int(r[k]), "events")
        verify([float(a[r["metric"]]) for a in sub if a[r["metric"]]], r)
    paired = defaultdict(list)
    for r in load("paired"):
        a, b = r["contrast"].split("-")
        i = r["metric"]
        left, right = [m[(*key(r), k, r["seed"])][i] for k in (a, b)]
        if not left or not right:
            check(not r["difference"], "undefined")
            continue
        d = float(left) - float(right)
        check(abs(d - float(r["difference"])) < 1e-12, "pair")
        paired[(*key(r), r["contrast"], i)].append(d)
    for r in load("contrasts"):
        verify(paired[(*key(r), r["contrast"], r["metric"])], r)
    if stage == "S3":
        dec = read(p / "primary.json")
        values = paired["stress", "clean", "reconstructed", "all", "1024-drop", "rmse"]
        test = ttest_1samp(values, 0, alternative="less")
        check(
            math.isclose(test.pvalue, dec["p_less"], rel_tol=1e-9)
            and abs(test.confidence_interval(0.95).high - dec["upper95"]) < 1e-10,
            "primary",
        )
    print(stage, len(W), "verified")


if __name__ == "__main__":
    import sys

    audit_history()
    for stage in sys.argv[1:]:
        audit(stage)
