from common import ROOT, read, save, check, sha
from guard_run import base, out, seal, fresh, MATRIX, UNCHANGED, AP_CASES
from event_report import ratio, interval, sign, table
from guard_field import decide
from math import sqrt
from statistics import mean, stdev
from scipy.stats import t


def main():
    token = seal()
    for stage in ("transport", "core", "results"):
        for p, h in read(base / stage / "manifest.json")["files"].items():
            check(sha(ROOT / p) == h, p)
    check(len(list(out.glob("*/*.json"))) == len(fresh) * len(MATRIX), "incomplete matrix")
    data = {}
    rows = []
    changed = []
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
        jobs = {c: read(out / c / f"{seed}.json") for c in MATRIX}
        check(len({j["threshold"] for j in jobs.values()}) == 1, "threshold")
        for c, j in jobs.items():
            check(
                (j["case"], j["seed"], j["lock"], j["transport"], j["selection"])
                == (c, seed, token, tr["trace"], tr["selected_hash"]),
                "job",
            )
            name = c.removeprefix("estimated_")
            check(all(j[k] == jobs[name][k] for k in ("world", "payload")), "pair")
            if c in AP_CASES:
                path = base / "core" / c.split("_")[0] / "negative" / f"{seed}.json"
                d = read(path)
                check(
                    sha(path) == j["ap"]
                    and d["lock"] == sha(base / "core/manifest.json")
                    and d["peak"] <= 8 + 1e-9
                    and d["diagnostics"]["used"] == tr["used"]
                    and (d["selected_hash"], d["readings"], d["world"])
                    == (j["selection"], j["payload"], j["world"]),
                    "AP",
                )
                if d["diagnostics"]["failure_rate"]:
                    failures.append([c, seed])
            for clock, lag in (("live", 0), ("reconstructed", 6)):
                v = j["clock"][clock]
                different = v["hashes"]["sparse"] != v["hashes"]["guard"]
                if name in UNCHANGED and different:
                    changed.append([seed, c, clock])
                check(v["offsets"] or not different, "routing")
                for method in ("sparse", "profile", "guard"):
                    for row in v[method]:
                        if decide(row, "sparse"):
                            check(
                                row[3] > 36 and row[17] >= 25 and row[5] == row[18] == 0, "margins"
                            )
                for area in ("local", "grid"):
                    support = {(s[area]["n"], s[area]["events"]) for s in v["scores"].values()}
                    check(
                        len(support) == 1
                        and next(iter(support))[0] == (384 if area == "local" else 638976),
                        "support",
                    )
                    for method, score in v["scores"].items():
                        x = dict(score[area])
                        n, y, p, f = (x[k] for k in ("n", "events", "tp", "fp"))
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
                        data.setdefault((c, clock, area, method), []).append(x)
                        rows.append(
                            dict(seed=seed, case=c, clock=clock, area=area, method=method, **x)
                        )
    table(out / "worlds.csv", rows)
    summary = []
    for (c, clock, area, method), xs in data.items():
        check(len(xs) == 12, "paired worlds")
        for k in (
            "recall",
            "precision",
            "first",
            "since_event",
            "rmse",
            "tp",
            "fp",
            "fpr",
            "events",
        ):
            vals = [x[k] for x in xs]
            summary.append(
                dict(
                    case=c,
                    clock=clock,
                    area=area,
                    method=method,
                    key=k,
                    **interval(vals),
                    total=sum(vals) if k in ("fp", "tp", "events") else None,
                )
            )
    table(out / "summary.csv", summary)
    tests = {}
    gates = {}
    diagnostic = {}
    for prefix, ref in (("", "AP"), ("estimated_", "public_physics")):
        present = prefix + "hidden_negative"
        absent = prefix + "absent_negative"
        for clock, target in (("live", 0.85), ("reconstructed", 0.90)):

            def vec(method, k, area="local", case=present, when=clock):
                return [x[k] for x in data[case, when, area, method]]

            key = present + "_" + clock

            def gate(method, k, threshold, area="local", higher=True, fn=vec):
                v = fn(method, k, area)
                return None not in v and (mean(v) >= threshold if higher else mean(v) <= threshold)

            g = dict(
                alarm=gate("guard_alarm", "recall", target),
                field=gate("guard", "recall", target),
                all_detected=all(vec("guard_alarm", "tp")),
            )
            if clock == "live":
                for label, metric, k, direction in (
                    ("recall", "_alarm", "recall", 1),
                    ("rmse", "", "rmse", -1),
                ):
                    diffs = [
                        direction * (a - b)
                        for a, b in zip(
                            vec("guard" + metric, k), vec("sparse" + metric, k), strict=True
                        )
                        if a is not None and b is not None
                    ]
                    tests[key + "_" + label] = sign(diffs)
                g.update(
                    precision=gate("guard_alarm", "precision", 0.85, "grid"),
                    delay=gate("guard_alarm", "first", 3, higher=False),
                    after=gate("guard_alarm", "since_event", 1.5, higher=False),
                    rmse=mean(vec("guard", "rmse")) <= 0.70 * mean(vec(ref, "rmse")),
                )
            extra = [
                a - b
                for a, b in zip(
                    vec("guard", "fpr", "grid", absent),
                    vec(ref, "fpr", "grid", absent),
                    strict=True,
                )
            ]
            upper = mean(extra) + t.isf(0.05, 11) * stdev(extra) / sqrt(12)
            diagnostic[key] = float(upper)
            g.update(
                absent_fpr=bool(upper < 0.002),
                absent_fp=sum(vec("guard_alarm", "fp", "grid", absent))
                <= sum(vec("sparse_alarm", "fp", "grid", absent)),
            )
            gates[key] = g
    for case in (
        "mixed",
        "estimated_mixed",
        "shift_first",
        "estimated_shift_first",
        "cluster_first",
        "estimated_cluster_first",
    ):
        for clock in ("live", "reconstructed"):
            totals = {
                m: sum(x["fp"] for x in data[case, clock, "grid", m + "_alarm"])
                for m in ("sparse", "profile", "guard")
            }
            diagnostic[case + "_" + clock] = totals
            gates[case + "_" + clock] = {"preserve_mixed": totals["guard"] <= totals["sparse"]}
    pass_tests = all(r["n_world"] == 12 and r["p"] < 0.05 for r in tests.values())
    save(
        out / "primary.json",
        dict(
            tests=tests,
            gates=gates,
            solver_failure=failures,
            changed_controls=changed,
            diagnostics=diagnostic,
            sign_intersection=bool(pass_tests),
            all_checks=bool(
                pass_tests
                and not failures
                and not changed
                and all(all(g.values()) for g in gates.values())
            ),
        ),
    )


if __name__ == "__main__":
    main()
