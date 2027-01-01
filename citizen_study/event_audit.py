"""Independent audit from per-world JSON. No simulator and no unknown ratios assigned a zero."""

from common import HERE, read, sha, check, identity, save, ROOT
import csv, math
from statistics import mean, stdev
from itertools import product
from scipy.stats import t

B = HERE / "event"
D = B / "results"


def csvrows(path):
    with path.open(encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def eq(x, y):
    if x is None or y is None:
        check(x == y or (x in (None, "") and y in (None, "")), "null support")
    else:
        check(math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=1e-10), f"{x} != {y}")


def audit():
    plan = read(B / "transport_design.json")
    seeds = plan["fresh"]
    cases = read(D / "manifest.json")["cases"]
    check(len(set(seeds)) == len(set(cases)) == 12, "size")
    for stage in ("transport", "core", "results"):
        for f, h in read(B / stage / "manifest.json")["files"].items():
            check(sha(ROOT / f) == h, f)
    metrics = {}
    previous = set()
    for f, k in [
        ("protocol.json", "joint_seeds"),
        ("protocol.json", "S3_seeds"),
        ("extension/design.json", "fresh"),
        ("extension/confirmation/design.json", "fresh"),
    ]:
        previous.update(read(HERE / f)[k])
    check(not previous.intersection(seeds), "overlap")
    for seed in seeds:
        meta = read(B / "transport" / f"{seed}.json")
        m = meta["metrics"]
        check(
            meta["seed"] == seed and meta["lock"] == sha(B / "transport/manifest.json"), "transport"
        )
        check(
            meta["peak_spent"] <= 83200
            and m["max_live_tokens"] <= 4
            and m["max_live_copies"] <= 4
            and m["token_violations"] == m["audit_capacity_rejected"] == 0
            and m["receipt_issued"] == m["audit_terminal_issued"]
            and m["max_contact_direction_bytes"] <= 1024
            and m["max_control_direction_bytes"] <= 128
            and m["max_raw_buffer_bytes"] <= 18432
            and m["max_release_buffer_bytes"] <= 6144,
            "resource",
        )
        q = set()
        background = set()
        for case in cases:
            d = read(D / case / f"{seed}.json")
            check(
                (seed, case, sha(D / "manifest.json")) == (d["seed"], d["case"], d["lock"]), "job"
            )
            check(
                d["trace"] == meta["trace"] and d["selection"] == meta["selected_hash"], "selection"
            )
            q.add(d["threshold"])
            background.add(d["background"])
            if case in cases[:6]:
                src, mode = case.split("_")
                dep = B / "core" / src / mode / f"{seed}.json"
                old = read(dep)
                check(
                    sha(dep) == d["core"]
                    and old["peak"] <= 8.000000001
                    and all(old[k] == d[k] for k in ("trace", "world", "readings", "seed"))
                    and old["lock"] == sha(B / "core/manifest.json"),
                    "core",
                )
            for clock in ("live", "reconstructed"):
                row = d["clocks"][clock]
                for hr, yes, gain, width, r, c, age, amp in row["fit"]:
                    check(
                        0 <= hr < 624
                        and 0 <= amp <= 7
                        and width in [3, 4, 5]
                        and 0 <= r <= 32 - width
                        and 0 <= c <= 32 - width
                        and 3 <= age <= 32
                        and (not yes or gain > 12),
                        "fit",
                    )
                arms = row["metrics"]
                for area in ("local", "grid"):
                    for arm, k in arms.items():
                        x = k[area]
                        n, p, tp, fp = [x[f] for f in ("n", "events", "tp", "fp")]
                        check(0 <= tp <= p <= n and 0 <= fp <= n - p, "counts")
                        values = dict(x)
                        values.update(
                            precision=tp / (tp + fp) if tp + fp else None,
                            recall=tp / p if p else None,
                            fpr=fp / (n - p) if n > p else None,
                            rmse=(x["sse"] / n) ** 0.5 if x["sse"] is not None else None,
                        )
                        for label in ("first", "since_event"):
                            if x[label] is not None and clock == "reconstructed":
                                values[label] += 6
                        metrics[case, clock, area, arm, seed] = values
                    if case in cases[:6]:
                        for num in ["tp", "fp"]:
                            for arm in ["G", "H", "F"]:
                                parent = "F_union" if arm == "F" else arm
                                eq(
                                    arms[parent][area][num],
                                    arms["AP"][area][num] + arms[arm + "_new"][area][num],
                                )
                                check(
                                    arms[arm + "_new"][area][num]
                                    <= arms[arm + "_alarm"][area][num],
                                    "union",
                                )
                        check(arms["AP"]["digest"] == old["scores"][clock]["prediction"], "AP")
        check(len(q) == len(background) == 1, "paired context")
    rows = csvrows(D / "worlds.csv")

    def key(r):
        return tuple(r[k] for k in ("case", "clock", "region", "method"))

    check(len(rows) == len(metrics) == len({(*key(r), r["seed"]) for r in rows}) == 5184, "scores")
    for r in rows:
        for k, x in metrics[(*key(r), int(r["seed"]))].items():
            eq(r[k], x)
    summary = csvrows(D / "summary.csv")
    check(len(summary) == len({(*key(r), r["metric"]) for r in summary}) == 3888, "summary")
    for r in summary:
        cells = [metrics[(*key(r), s)] for s in seeds]
        values = [a[r["metric"]] for a in cells if a[r["metric"]] is not None]
        n = len(values)
        eq(r["n_world"], n)
        eq(r["mean"], mean(values) if n else None)
        if n >= 2:
            half = t.ppf(0.975, n - 1) * stdev(values) / math.sqrt(n)
            eq(r["low"], mean(values) - half)
            eq(r["high"], mean(values) + half)
        for k in ("events", "tp", "fp"):
            eq(r[k], sum(x[k] for x in cells))
    pairs = csvrows(D / "paired.csv")
    check(
        {(int(r["seed"]), r["case"]) for r in pairs} == set(product(seeds, cases[:6]))
        and len(pairs) == 72,
        "pairing",
    )
    for r in pairs:

        def metric(arm, k, area="local"):
            return metrics[r["case"], "live", area, arm, int(r["seed"])][k]

        eq(r["avoided_fp"], metric("F_alarm", "fp", "grid") - metric("H_alarm", "fp", "grid"))
        eq(
            r["recall_gain"],
            metric("H", "recall") - metric("AP", "recall") if metric("H", "events") else None,
        )
        eq(r["rmse_change"], metric("H", "rmse") - metric("AP", "rmse"))
    result = read(D / "primary.json")
    for k, case, column in [
        ("gain", "hidden_clean", "recall_gain"),
        ("avoided_fp", "absent_positive", "avoided_fp"),
    ]:
        vals = [float(r[column]) for r in pairs if r["case"] == case and r[column]]
        eq(result[k]["mean"], mean(vals))
        n = sum(x != 0 for x in vals)
        w = sum(x > 0 for x in vals)
        eq(result[k]["p"], sum(math.comb(n, i) for i in range(w, n + 1)) / 2**n)

    def vector(case, arm, metric, region="local"):
        return [metrics[case, "live", region, arm, s][metric] for s in seeds]

    expected = {}
    for k, arm, measure, case, region, limit in [
        ("field_recall", "H", "recall", "hidden_clean", "local", 0.70),
        ("alarm_recall", "H_alarm", "recall", "hidden_clean", "local", 0.75),
        ("precision", "H_alarm", "precision", "hidden_clean", "local", 0.90),
        ("attack_precision", "H_alarm", "precision", "absent_positive", "grid", 0.70),
        ("delay", "H_alarm", "first", "hidden_clean", "local", 3),
    ]:
        v = [x for x in vector(case, arm, measure, region) if x is not None]
        eq(len(v), result["measures"][k]["n_world"])
        eq(mean(v) if v else None, result["measures"][k]["mean"])
        expected[k] = (
            None if len(v) != 12 else (mean(v) <= limit if k == "delay" else mean(v) >= limit)
        )
    for k, c, r, limit in [
        ("local", "hidden_clean", "local", 0.70),
        ("clean", "absent_clean", "grid", 1.05),
    ]:
        ratio = mean(vector(c, "H", "rmse", r)) / mean(vector(c, "AP", "rmse", r))
        eq(ratio, result[k + "_ratio"])
        expected[k + "_rmse"] = ratio <= limit
    uppers = []
    for c in ("absent_clean", "absent_negative", "absent_positive"):
        v = [x - y for x, y in zip(vector(c, "H", "fpr", "grid"), vector(c, "AP", "fpr", "grid"))]
        uppers.append(mean(v) + t.ppf(0.95, 11) * stdev(v) / math.sqrt(12))
        eq(uppers[-1], result["added_fpr"][c]["upper95"])
    expected["fpr"] = max(uppers) < 0.002
    expected["signs"] = all(result[k]["p"] < 0.05 for k in ["gain", "avoided_fp"])
    expected["core_complete"] = not any(
        read(p)["diagnostics"]["failure_rate"] for p in (B / "core").glob("*/*/*.json")
    )
    check(expected == result["criteria"], "gates")
    check(result["overall"] == all(result["criteria"].values()), "decision")
    files = [
        p for p in B.rglob("*") if p.suffix in (".csv", ".json") and p.name != "checksums.json"
    ]
    if (B / "checksums.json").exists():
        check(read(B / "checksums.json") == identity(files), "checksums")
    else:
        save(B / "checksums.json", identity(files))
    print(
        "Verified 12 traces, 72 core controls, 144 scenarios, 5184 scores, 3888 summaries and 72 paired contrasts."
    )


if __name__ == "__main__":
    audit()
