"""Paired world contrasts, score and support accounting for adaptive study."""

from common import ROOT, read, save, sha, identity, check
from adaptive_run import base, out, seal, fresh, MATRIX, cases, MODES, ESTIMATED
from adaptive_field import decide
from event_report import table, interval, sign, ratio
from statistics import mean, stdev
from math import sqrt
from scipy.stats import t


def main():
    token = seal()
    for stage in ("transport", "core", "results"):
        for p, h in read(base / stage / "manifest.json")["files"].items():
            check(sha(ROOT / p) == h, p)
    check(len(list(out.glob("*/*.json"))) == 216, "incomplete matrix")
    data = {}
    rows = []
    failures = []
    for seed in fresh:
        tr = read(base / "transport" / f"{seed}.json")
        m = tr["metrics"]
        check(
            tr["seed"] == seed
            and tr["lock"] == sha(base / "transport/manifest.json")
            and tr["peak_spent"] <= 83200
            and m["token_violations"] == m["audit_capacity_rejected"] == 0
            and m["receipt_issued"] == m["audit_terminal_issued"]
            and m["max_contact_direction_bytes"] <= 1024
            and m["max_control_direction_bytes"] <= 128
            and m["max_raw_buffer_bytes"] <= 18432
            and m["max_release_buffer_bytes"] <= 6144
            and max(m["max_live_tokens"], m["max_live_copies"]) <= 4,
            "resource",
        )
        jobs = {case: read(out / case / f"{seed}.json") for case in MATRIX}
        check(len({j["threshold"] for j in jobs.values()}) == 1, "training threshold")
        for case, j in jobs.items():
            check(
                (j["seed"], j["case"], j["lock"], j["selection"], j["transport"])
                == (seed, case, token, tr["selected_hash"], tr["trace"]),
                "job",
            )
            est = case.startswith("estimated_")
            if est:
                ctrl = jobs[ESTIMATED[case[10:]]]
                check(
                    j["world"] == ctrl["world"]
                    and j["payload"] == ctrl["payload"]
                    and j["station_fit"],
                    "inputs",
                )
            if case in cases[:6]:
                src, mode = case.split("_")
                dep = base / "core" / src / mode / f"{seed}.json"
                d = read(dep)
                check(
                    sha(dep) == j["ap"]
                    and d["peak"] <= 8 + 1e-9
                    and d["lock"] == sha(base / "core/manifest.json")
                    and d["diagnostics"]["used"] == tr["used"]
                    and d["world"] == j["world"]
                    and d["readings"] == j["payload"]
                    and d["selected_hash"] == j["selection"],
                    "AP dependency",
                )
                if d["diagnostics"]["failure_rate"]:
                    failures.append((seed, case))
            for clock, lag in (("live", 0), ("reconstructed", 6)):
                body = j["clock"][clock]
                for row in body["proposals"]:
                    if decide(row, "sparse"):
                        check(
                            row[3] > 36 and row[17] >= 25 and row[5] == 0 and not row[18],
                            "fixed margins",
                        )
                scores = body["scores"]
                expected = set(MODES)
                if case in (
                    "hidden_clean",
                    "small",
                    "cluster",
                    "large_bias",
                    "hidden_positive",
                    "absent_positive",
                ):
                    expected.update(("H", "previous"))
                if case in ("estimated_hidden", "estimated_absent"):
                    expected.add("previous")
                if case == "estimated_hidden":
                    expected.add("recalibrated")
                labels = {k + s for k in expected for s in ("", "_alarm", "_new")} | {
                    "public_physics"
                }
                if est:
                    labels.add("previous_public")
                if case in cases[:6]:
                    labels.add("AP")
                if case == "absent_positive":
                    labels.update(("F_alarm", "F_new"))
                check(set(scores) == labels, "methods")
                for region in ("local", "grid"):
                    support = {(s[region]["n"], s[region]["events"]) for s in scores.values()}
                    check(
                        len(support) == 1
                        and (region != "grid" or next(iter(support))[0] == 638976),
                        "support",
                    )
                    for method, by_area in scores.items():
                        x = dict(by_area[region])
                        n, p, f, y = (x[k] for k in ("n", "tp", "fp", "events"))
                        check(0 <= p <= y <= n and 0 <= f <= n - y, "counts")
                        for k in ("first", "since_event"):
                            if x[k] is not None:
                                x[k] += lag
                        x.update(
                            recall=ratio(p, y),
                            precision=ratio(p, p + f),
                            fpr=ratio(f, n - y),
                            rmse=sqrt(x["sse"] / n) if x["sse"] is not None else None,
                        )
                        data.setdefault((case, clock, region, method), []).append(x)
                        rows.append(
                            dict(
                                seed=seed, case=case, clock=clock, region=region, method=method, **x
                            )
                        )
    table(out / "worlds.csv", rows)

    def vec(case, method, k, region="local", clock="live"):
        return [x[k] for x in data[case, clock, region, method]]

    def delta(c, a, b, k, r="local", clock="live", lower=False):
        return [
            (y - x if lower else x - y)
            for x, y in zip(vec(c, a, k, r, clock), vec(c, b, k, r, clock), strict=True)
            if x is not None and y is not None
        ]

    summary = []
    contrasts = []
    for (case, clock, reg, method), xs in data.items():
        check(len(xs) == 12, "worlds")
        for k in (
            "recall",
            "precision",
            "fpr",
            "rmse",
            "first",
            "since_event",
            "fp",
            "tp",
            "hours",
        ):
            summary.append(
                dict(
                    case=case,
                    clock=clock,
                    region=reg,
                    method=method,
                    metric=k,
                    **interval([x[k] for x in xs]),
                    total_tp=sum(x["tp"] for x in xs),
                    total_fp=sum(x["fp"] for x in xs),
                )
            )
            if method not in ("sparse", "sparse_alarm"):
                continue
            for ref in (
                "H",
                "previous",
                "public_physics",
                "previous_public",
                "AP",
                "early",
                "plain",
                "adaptive",
                "recalibrated",
            ):
                label = ref if method == "sparse" else ref + "_alarm"
                if (case, clock, reg, label) in data:
                    contrasts.append(
                        dict(
                            case=case,
                            clock=clock,
                            region=reg,
                            method=method,
                            metric=k,
                            reference=label,
                            **interval(delta(case, method, label, k, reg, clock)),
                        )
                    )
    table(out / "summary.csv", summary)
    table(out / "contrasts.csv", contrasts)
    A = "sparse_alarm"
    tests = {
        "clean_H": sign(delta("hidden_clean", "sparse", "H", "recall")),
        "small_H": sign(delta("small", A, "H_alarm", "recall")),
        "cluster_H": sign(delta("cluster", A, "H_alarm", "fp", "grid", lower=True)),
        "est_previous": sign(delta("estimated_hidden", A, "previous_alarm", "recall")),
        "cluster_previous": sign(delta("cluster", A, "previous_alarm", "fp", "grid", lower=True)),
        "est_public": sign(
            delta("estimated_hidden", "sparse", "public_physics", "rmse", lower=True)
        ),
    }
    retention = {
        "vs_AP": sign(delta("hidden_clean", "sparse", "AP", "recall")),
        "vs_F": sign(delta("absent_positive", A, "F_alarm", "fp", "grid", lower=True)),
    }
    goals = {}
    gates = {}

    def gate(name, c, method, k, limit, r="local", clock="live", lower=False):
        x = interval(vec(c, method, k, r, clock))
        goals[name] = x
        gates[name] = (
            None
            if x["n_world"] != 12
            else bool(x["mean"] <= limit if lower else x["mean"] >= limit)
        )

    gate("field", "hidden_clean", "sparse", "recall", 0.85)
    gate("recon", "hidden_clean", "sparse", "recall", 0.9, clock="reconstructed")
    gate("alarm", "hidden_clean", A, "recall", 0.75)
    gate("precision", "hidden_clean", A, "precision", 0.95)
    gate("delay", "hidden_clean", A, "first", 3, lower=True)
    gate("since", "hidden_clean", A, "since_event", 1.5, lower=True)
    gate("small", "small", A, "recall", 0.5)
    gate("plus12", "hidden_positive", A, "precision", 0.85, "grid")
    gate("absent12", "absent_positive", A, "precision", 0.7, "grid")
    gate("estimated", "estimated_hidden", A, "recall", 0.85)
    gate("estimated_recon", "estimated_hidden", A, "recall", 0.9, clock="reconstructed")
    for name, c, r, limit in (
        ("local", "hidden_clean", "local", 0.70),
        ("clean", "absent_clean", "grid", 1.05),
    ):
        goals[name] = mean(vec(c, "sparse", "rmse", r)) / mean(vec(c, "AP", "rmse", r))
        gates[name] = goals[name] <= limit
    for c, ref in (
        ("cluster", "H_alarm"),
        ("cluster", "previous_alarm"),
        ("large_bias", "H_alarm"),
    ):
        v = ratio(sum(vec(c, A, "fp", "grid")), sum(vec(c, ref, "fp", "grid")))
        goals[c + ref] = None if v is None else 1 - v
        gates[c + ref] = None if v is None else bool(1 - v >= 0.9)
    for c in ("absent_clean", "absent_positive", "absent_negative", "estimated_absent"):
        d = delta(
            c, "sparse", "public_physics" if c.startswith("estimated") else "AP", "fpr", "grid"
        )
        upper = mean(d) + t.isf(0.05, 11) * stdev(d) / sqrt(12)
        goals[c + "_upper"] = float(upper)
        gates[c + "_upper"] = bool(upper < 0.002)
    gates["solver"] = not failures
    conjunction = all(x["n_world"] == 12 and x["p"] < 0.05 for x in tests.values())
    save(
        out / "primary.json",
        dict(
            goals=goals,
            gates=gates,
            tests=tests,
            retention=retention,
            failures=failures,
            conjunction=bool(conjunction),
            overall=bool(conjunction and all(gates.values())),
            worlds=len(fresh),
            jobs=len(jobs) * len(fresh),
        ),
    )
    checks = base / "checksums.json"
    inv = identity([p for p in base.rglob("*") if p.suffix in (".csv", ".json") and p != checks])
    if checks.exists():
        check(read(checks) == inv, "checksum mismatch")
    else:
        save(checks, inv)
    print(len(rows), len(summary), len(contrasts), gates)


if __name__ == "__main__":
    main()
