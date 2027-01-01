"""Independent arithmetic, support, gate and change-of-clock checks from compact evidence."""

from common import HERE, ROOT, check, read, sha
import csv
import math
from statistics import mean, stdev
from scipy.stats import t

BASE = HERE / "adaptive"
OUT = BASE / "results"


def close(x, y):
    if x is None:
        check(y is None or y == "", "invalid denominator")
    else:
        check(math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-10), f"{x} vs {y}")


def rows(name):
    with (OUT / (name + ".csv")).open(encoding="utf8") as f:
        yield from csv.DictReader(f)


def interval(r, x):
    x = [v for v in x if v is not None]
    close(len(x), r["n_world"])
    close(mean(x) if x else None, r["mean"])
    if len(x) > 1:
        half = t.ppf(0.975, len(x) - 1) * stdev(x) / math.sqrt(len(x))
        close(mean(x) - half, r["low"])
        close(mean(x) + half, r["high"])


def audit():
    for p, v in read(BASE / "checksums.json").items():
        check(sha(ROOT / p) == v, p)
    for folder in ("transport", "core", "results"):
        for p, v in read(BASE / folder / "manifest.json")["files"].items():
            check(sha(ROOT / p) == v, p)
    manifest = read(OUT / "manifest.json")
    seeds = manifest["seeds"]
    cases = manifest["cases"]
    check(len(set(seeds)) == 12 and len(set(cases)) == 18, "matrix")
    for name, k in (
        ("protocol.json", "joint_seeds"),
        ("protocol.json", "S3_seeds"),
        ("extension/design.json", "fresh"),
        ("extension/confirmation/design.json", "fresh"),
        ("event/transport_design.json", "fresh"),
        ("followup/transport_design.json", "fresh"),
        ("entrant/transport_design.json", "fresh"),
    ):
        check(not set(seeds) & set(read(HERE / name)[k]), name)
    data = {}
    for seed in seeds:
        tr = read(BASE / "transport" / f"{seed}.json")
        check(tr["same_epoch"] <= tr["used"] <= tr["timely"] <= tr["eligible"], "transport")
        jobs = {case: read(OUT / case / f"{seed}.json") for case in cases}
        for case, job in jobs.items():
            check(
                job["lock"] == sha(OUT / "manifest.json")
                and job["seed"] == seed
                and job["case"] == case,
                "job",
            )
            check(
                job["selection"] == tr["selected_hash"] and job["transport"] == tr["trace"],
                "fixed support",
            )
            if job["estimated"]:
                old, op = job["previous_stencil"], job["stencil"]
                mass = old[0] + 4 * old[1]
                close(mass, op[0] + 4 * op[1])
                check(op[0] >= 0.7 * mass and op[1] >= 0 and mass <= 0.980001, "projection")
            if job["ap"]:
                src, kind = case.split("_")
                p = BASE / "core" / src / kind / f"{seed}.json"
                dep = read(p)
                check(
                    sha(p) == job["ap"]
                    and dep["world"] == job["world"]
                    and dep["readings"] == job["payload"]
                    and dep["source"] == src
                    and dep["mode"] == kind
                    and dep["seed"] == seed,
                    "AP",
                )
            for clock, lag in (("live", 0), ("reconstructed", 6)):
                rec = job["clock"][clock]
                scores = rec["scores"]
                check(
                    len({row[0] for row in rec["proposals"]}) == len(rec["proposals"]),
                    "proposal count",
                )
                for key, metrics in scores.items():
                    for region, m in metrics.items():
                        n, p, f, y = (m[v] for v in ("n", "tp", "fp", "events"))
                        size = {
                            "small": 162,
                            "estimated_small": 162,
                            "small_unseen": 96,
                            "intermittent_unseen": 144,
                        }.get(case, 384)
                        check(n == (638976 if region == "grid" else size), "footprint")
                        check(
                            (p == 0) == (m["first"] is None) == (m["since_event"] is None), "delay"
                        )
                        if p:
                            check(0 <= m["since_event"] <= m["first"] < 624, "clock")
                        result = dict(m)
                        result.update(
                            recall=p / y if y else None,
                            precision=p / (p + f) if p + f else None,
                            rmse=math.sqrt(m["sse"] / n) if m["sse"] is not None else None,
                            fpr=f / (n - y) if n > y else None,
                        )
                        for k in ("first", "since_event"):
                            if p:
                                result[k] += lag
                        data[case, clock, region, key, seed] = result
                        if key == "AP":
                            original = dep["scores"][clock]
                            close(original["threshold"], job["threshold"])
                            if region == "local":
                                original = original["local"]
                            for k in ("n", "tp", "fp", "events", "sse"):
                                close(m[k], original[k])
                        if key in ("early", "plain", "adaptive", "sparse") and job["ap"]:
                            for k in ("tp", "fp"):
                                close(
                                    m[k], scores["AP"][region][k] + scores[key + "_new"][region][k]
                                )
                for area in ("grid", "local"):
                    for k in ("tp", "fp", "hours"):
                        v = [
                            scores[key + "_alarm"][area][k]
                            for key in ("adaptive", "sparse", "early")
                        ]
                        check(v == sorted(v), "early vs confirmed")
    seen = set()

    def index(r):
        return (r["case"], r["clock"], r["region"], r["method"])

    for r in rows("worlds"):
        key = (*index(r), int(r["seed"]))
        check(key not in seen, "duplicate")
        seen.add(key)
        for k, v in data[key].items():
            close(v, r[k])
    check(seen == set(data), "scores")
    count = 0
    for r in rows("summary"):
        key = index(r)
        b = [data[(*key, s)] for s in seeds]
        for k in ("tp", "fp"):
            close(sum(a[k] for a in b), r["total_" + k])
        interval(r, [a[r["metric"]] for a in b])
        count += 1
    check(count * 12 == len(data) * 9, "summary rows")
    ncontrast = 0
    for r in rows("contrasts"):
        key = index(r)
        d = []
        for s in seeds:
            left = data[(*key, s)][r["metric"]]
            right = data[(*key[:3], r["reference"], s)][r["metric"]]
            if left is not None and right is not None:
                d.append(left - right)
        interval(r, d)
        ncontrast += 1
    p = read(OUT / "primary.json")
    for key, c, area, new, old, metric, sign in (
        ("clean_H", "hidden_clean", "local", "sparse", "H", "recall", 1),
        ("small_H", "small", "local", "sparse_alarm", "H_alarm", "recall", 1),
        ("cluster_H", "cluster", "grid", "sparse_alarm", "H_alarm", "fp", -1),
        (
            "est_previous",
            "estimated_hidden",
            "local",
            "sparse_alarm",
            "previous_alarm",
            "recall",
            1,
        ),
        ("cluster_previous", "cluster", "grid", "sparse_alarm", "previous_alarm", "fp", -1),
        ("est_public", "estimated_hidden", "local", "sparse", "public_physics", "rmse", -1),
        ("vs_AP", "hidden_clean", "local", "sparse", "AP", "recall", 1),
        ("vs_F", "absent_positive", "grid", "sparse_alarm", "F_alarm", "fp", -1),
    ):
        x = []
        for s in seeds:
            a, b = (data[c, "live", area, m, s][metric] for m in (new, old))
            if a is not None and b is not None:
                x.append(sign * (a - b))
        test = p["tests" if key in p["tests"] else "retention"][key]
        interval(test, x)
        wins = sum(v > 0 for v in x)
        n = sum(v != 0 for v in x)
        close(wins, test["wins"])
        close(n, test["nonzero"])
        close(sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n, test["p"])
    check(
        p["conjunction"] == all(v["p"] < 0.05 and v["n_world"] == 12 for v in p["tests"].values()),
        "tests",
    )
    check(p["overall"] == (p["conjunction"] and all(p["gates"].values())), "gates")
    print(
        "Verified",
        len(data),
        "scores,",
        count,
        "summaries,",
        ncontrast,
        "contrasts, 8 sign tests and resource identities.",
    )


if __name__ == "__main__":
    audit()
