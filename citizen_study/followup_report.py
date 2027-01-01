"""World-paired reporting with undefined precision and censoring retained."""

from common import check, read, save, sha, identity, ROOT
from followup_run import base, out, MATRIX, NAMES, fresh, seal, cases
from event_report import table, interval, sign, ratio
from collections import defaultdict
from math import sqrt
from scipy.stats import t
from statistics import mean, stdev

FRESH_CLOCKS = ("live", "reconstructed")
AREAS = ("local", "grid")


def report():
    token = seal()
    plan = read(base / "design.json")
    for stage in ("transport", "core", "results"):
        for path, hash_value in read(base / stage / "manifest.json")["files"].items():
            check(sha(ROOT / path) == hash_value, "changed dependency " + path)
    check(len(list(out.glob("*/*.json"))) == len(fresh) * len(MATRIX), "incomplete matrix")
    rows = []
    vals = {}
    from_followup = plan["primary"]
    flags = []
    for seed in fresh:
        transport = read(base / "transport" / f"{seed}.json")
        metrics = transport["metrics"]
        check(
            transport["seed"] == seed
            and transport["lock"] == sha(base / "transport/manifest.json")
            and transport["peak_spent"] <= 83200
            and metrics["receipt_issued"] == metrics["audit_terminal_issued"]
            and metrics["max_live_tokens"] <= 4
            and metrics["max_live_copies"] <= 4
            and metrics["max_contact_direction_bytes"] <= 1024
            and metrics["max_control_direction_bytes"] <= 128
            and metrics["max_raw_buffer_bytes"] <= 18432
            and metrics["max_release_buffer_bytes"] <= 6144
            and metrics["token_violations"] == 0
            and metrics["audit_capacity_rejected"] == 0,
            "transport",
        )
        for case in MATRIX:
            job = read(out / case / f"{seed}.json")
            check(
                job["lock"] == token
                and (job["seed"], job["case"]) == (seed, case)
                and job["transport"] == transport["trace"]
                and job["selection"] == transport["selected_hash"],
                "job support",
            )
            if case in cases[:6]:
                src, mode = case.split("_")
                dep = base / "core" / src / mode / f"{seed}.json"
                r = read(dep)
                check(
                    sha(dep) == job["ap"]
                    and r["peak"] <= 8.000000001
                    and r["readings"] == job["payload"]
                    and r["diagnostics"]["used"] == transport["used"]
                    and r["lock"] == sha(base / "core/manifest.json"),
                    "AP identity",
                )
                if r["diagnostics"]["failure_rate"]:
                    flags.append([seed, case, r["diagnostics"]["failure_rate"]])
            for clock in FRESH_CLOCKS:
                methods = job["clock"][clock]["scores"]
                check(len(methods) == (25 if case in cases[:6] else 22), "methods")
                for region in AREAS:
                    den = {(s[region]["n"], s[region]["events"]) for s in methods.values()}
                    check(
                        len(den) == 1 and (region != "grid" or next(iter(den))[0] == 638976),
                        "denominator",
                    )
                    for method, blocks in methods.items():
                        d = dict(blocks[region])
                        p, f, n, y = (d[k] for k in ("tp", "fp", "n", "events"))
                        check(0 <= p <= y <= n and 0 <= f <= n - y, "counts")
                        for k in ("first", "since_event"):
                            if d[k] is not None and clock == "reconstructed":
                                d[k] += 6
                        d.update(
                            recall=ratio(p, y),
                            precision=ratio(p, p + f),
                            fpr=ratio(f, n - y),
                            rmse=None if d["sse"] is None else sqrt(d["sse"] / n),
                        )
                        vals[case, clock, region, method, seed] = d
                        rows.append(
                            dict(
                                seed=seed, case=case, clock=clock, region=region, method=method, **d
                            )
                        )
    table(out / "worlds.csv", rows)
    by = defaultdict(list)
    for k, v in vals.items():
        by[k[:4]].append(v)
    headers = ("case", "clock", "region", "method")
    indices = ("rmse", "first", "since_event", "recall", "precision", "fpr", "hours", "tp", "fp")
    summary = []
    for k, vs in by.items():
        check(len(vs) == len(fresh), "summary support")
        for metric in indices:
            summary.append(
                dict(
                    zip(headers, k),
                    metric=metric,
                    **interval([v[metric] for v in vs]),
                    total_tp=sum(v["tp"] for v in vs),
                    total_fp=sum(v["fp"] for v in vs),
                )
            )
    table(out / "summary.csv", summary)
    comparisons = []
    for (case, clock, area, method), vs in by.items():
        if method not in (*NAMES, *(s + "_alarm" for s in NAMES)):
            continue
        for ref in ("AP", "public_physics", "H", "H_alarm", "multiscale", "multiscale_alarm"):
            if method == ref or (case, clock, area, ref) not in by:
                continue
            for m in indices:
                diff = []
                for s in fresh:
                    x, y = (vals[case, clock, area, name, s][m] for name in (method, ref))
                    if x is not None and y is not None:
                        diff.append((s, x - y))
                if diff:
                    comparisons.append(
                        dict(
                            case=case,
                            clock=clock,
                            region=area,
                            method=method,
                            reference=ref,
                            metric=m,
                            **interval([v for _, v in diff]),
                        )
                    )
    table(out / "contrasts.csv", comparisons)

    def vec(case, method, key, region="local", clock="live"):
        return [vals[case, clock, region, method, s][key] for s in fresh]

    def gain(case, new, old, key, region="local", lower=False):
        pair = zip(vec(case, new, key, region), vec(case, old, key, region), strict=True)
        return sign(
            [(y - x if lower else x - y) for x, y in pair if x is not None and y is not None]
        )

    def totals(case, method):
        b = by[case, "live", "grid", method]
        return {k: sum(v[k] for v in b) for k in ("tp", "fp", "hours")}

    goal = {
        "field_recall": interval(vec("hidden_clean", from_followup, "recall")),
        "reconstructed_recall": interval(
            vec("hidden_clean", from_followup, "recall", clock="reconstructed")
        ),
        "alarm_recall": interval(vec("hidden_clean", from_followup + "_alarm", "recall")),
        "clean_precision": interval(vec("hidden_clean", from_followup + "_alarm", "precision")),
        "latency": interval(vec("hidden_clean", from_followup + "_alarm", "first")),
        "since_exceedance": interval(vec("hidden_clean", from_followup + "_alarm", "since_event")),
        "small": interval(vec("small", from_followup + "_alarm", "recall")),
        "precision_plus12": interval(
            vec("hidden_positive", from_followup + "_alarm", "precision", "grid")
        ),
        "precision_absent_plus12": interval(
            vec("absent_positive", from_followup + "_alarm", "precision", "grid")
        ),
        "local_rmse_ratio": mean(vec("hidden_clean", from_followup, "rmse"))
        / mean(vec("hidden_clean", "AP", "rmse")),
        "clean_rmse_ratio": mean(vec("absent_clean", from_followup, "rmse", "grid"))
        / mean(vec("absent_clean", "AP", "rmse", "grid")),
    }
    attack = {}
    for case in ("absent_positive", "hidden_positive", "cluster", "large_bias", "mimic"):
        d = {s: totals(case, s + "_alarm") for s in ("H", *NAMES)}
        before = d["H"]["fp"]
        attack[case] = dict(
            counts=d,
            fp_reduction=(1 - d[from_followup]["fp"] / before) if before else None,
            paired=gain(case, from_followup + "_alarm", "H_alarm", "fp", "grid", True),
        )
    fprs = {}
    for case in ("absent_clean", "absent_positive", "absent_negative"):
        x = vec(case, from_followup, "fpr", "grid")
        y = vec(case, "AP", "fpr", "grid")
        d = [a - b for a, b in zip(x, y, strict=True)]
        fprs[case] = dict(**interval(d), upper95=mean(d) + t.isf(0.05, 11) * stdev(d) / sqrt(12))
    tests = {
        "recall": gain("hidden_clean", from_followup, "AP", "recall"),
        "clean_gain_vs_H": gain("hidden_clean", from_followup, "H", "recall"),
        "small": gain("small", from_followup + "_alarm", "H_alarm", "recall"),
        "cluster": attack["cluster"]["paired"],
        "retained_plus12": gain(
            "absent_positive", from_followup + "_alarm", "F_alarm", "fp", "grid", True
        ),
    }

    def passed(k, threshold, lower=False):
        r = goal[k]
        return (
            (r["mean"] <= threshold if lower else r["mean"] >= threshold)
            if r["n_world"] == 12
            else None
        )

    gates = dict(
        field_recall=passed("field_recall", 0.85),
        reconstructed=passed("reconstructed_recall", 0.9),
        alarm_recall=passed("alarm_recall", 0.75),
        precision=passed("clean_precision", 0.95),
        latency=passed("latency", 3, True),
        since_exceedance=passed("since_exceedance", 1.5, True),
        small=passed("small", 0.5),
        precision_plus12=passed("precision_plus12", 0.85),
        precision_absent_plus12=passed("precision_absent_plus12", 0.7),
        local_rmse=goal["local_rmse_ratio"] <= 0.7,
        clean_rmse=goal["clean_rmse_ratio"] <= 1.05,
        cluster=(attack["cluster"]["fp_reduction"] or 0) >= 0.9,
        large_bias=(attack["large_bias"]["fp_reduction"] or 0) >= 0.9,
        fpr=all(x["upper95"] < 0.002 for x in fprs.values()),
        solver=not flags,
    )
    gates = {k: None if v is None else bool(v) for k, v in gates.items()}
    save(
        out / "primary.json",
        dict(
            estimated_windows=len(MATRIX) * len(fresh),
            primary=from_followup,
            goals=goal,
            attack=attack,
            tests=tests,
            gates=gates,
            added_fpr=fprs,
            solver_flags=flags,
            co_primary_pass=bool(
                not flags
                and all(
                    tests[k]["p"] < 0.05 and tests[k]["n_world"] == 12
                    for k in ("clean_gain_vs_H", "small", "cluster")
                )
            ),
            overall=all(gates.values()),
            worlds=len(fresh),
        ),
    )
    manifest = base / "checksums.json"
    files = identity(
        [p for p in base.rglob("*") if p.suffix in (".csv", ".json") and p != manifest]
    )
    if manifest.exists():
        check(read(manifest) == files, "evidence checksum")
    else:
        save(manifest, files)
    print(len(rows), len(summary), len(comparisons), gates)


if __name__ == "__main__":
    report()
