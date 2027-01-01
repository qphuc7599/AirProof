"""Independent audit of exported row counts, rules and primary detection contrasts."""

from common import HERE, ROOT, read, sha, check
from collections import defaultdict
from statistics import mean, stdev
from scipy.stats import t
import csv, math

BASE = HERE / "followup"


def close(a, b):
    if a is None:
        check(b in ("", None), "unsupported denominator")
    else:
        check(math.isclose(a, float(b), abs_tol=1e-11, rel_tol=1e-10), "value mismatch")


def rows(file):
    with file.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def audit():
    files = read(BASE / "checksums.json")
    for path, digest in files.items():
        check(sha(ROOT / path) == digest, path)
    manifest = read(BASE / "results/manifest.json")
    design = read(BASE / "design.json")
    seeds, cases = manifest["seeds"], manifest["cases"]
    result = read(BASE / "results/primary.json")
    methods = defaultdict(list)
    world_rows = rows(BASE / "results/worlds.csv")
    keyed = {}
    for r in world_rows:
        key = tuple(r[k] for k in ("case", "clock", "region", "method"))
        identity = (*key, int(r["seed"]))
        check(identity not in keyed, "duplicate result")
        keyed[identity] = r
        methods[key].append(r)
    seen = set()
    for case in cases:
        for seed in seeds:
            d = read(BASE / "results" / case / f"{seed}.json")
            for clock, data in d["clock"].items():
                for method, groups in data["scores"].items():
                    for area, metrics in groups.items():
                        key = (case, clock, area, method, seed)
                        seen.add(key)
                        row = keyed[key]
                        for k in ("tp", "fp", "n", "events", "sse"):
                            close(metrics[k], row[k])
                        p, f, y, n = (metrics[k] for k in ("tp", "fp", "events", "n"))
                        close(p / y if y else None, row["recall"])
                        close(p / (p + f) if p + f else None, row["precision"])
                        close(f / (n - y) if n > y else None, row["fpr"])
                        close(
                            math.sqrt(metrics["sse"] / n) if metrics["sse"] is not None else None,
                            row["rmse"],
                        )
    check(seen == set(keyed), "incomplete table")
    for r in rows(BASE / "results/summary.csv"):
        key = tuple(r[k] for k in ("case", "clock", "region", "method"))
        col = r["metric"]
        values = [float(x[col]) for x in methods[key] if x[col] != ""]
        close(len(values), r["n_world"])
        close(mean(values) if values else None, r["mean"])
        if len(values) > 1:
            half = t.ppf(0.975, len(values) - 1) * stdev(values) / math.sqrt(len(values))
            close(mean(values) - half, r["low"])
            close(mean(values) + half, r["high"])
    candidate = design["primary"]
    for name, case, region, a, b, metric, direction in (
        ("recall", "hidden_clean", "local", candidate, "AP", "recall", 1),
        ("clean_gain_vs_H", "hidden_clean", "local", candidate, "H", "recall", 1),
        ("small", "small", "local", candidate + "_alarm", "H_alarm", "recall", 1),
        ("cluster", "cluster", "grid", candidate + "_alarm", "H_alarm", "fp", -1),
        ("retained_plus12", "absent_positive", "grid", candidate + "_alarm", "F_alarm", "fp", -1),
    ):
        diffs = []
        for s in seeds:
            x = keyed[case, "live", region, a, s][metric]
            y = keyed[case, "live", region, b, s][metric]
            if x != "" and y != "":
                diffs.append(direction * (float(x) - float(y)))
        n = sum(x != 0 for x in diffs)
        wins = sum(x > 0 for x in diffs)
        close(len(diffs), result["tests"][name]["n_world"])
        close(sum(math.comb(n, j) for j in range(wins, n + 1)) / 2**n, result["tests"][name]["p"])
    check(result["overall"] == all(result["gates"].values()), "final gate")
    print("Verified", len(seen), "world scores, population denominators and all paired sign tests.")


if __name__ == "__main__":
    audit()
