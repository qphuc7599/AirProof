"""Registered hidden-source analysis, unit = world, all gates required."""

from common import read, sha, save, check, ROOT
from analysis import table, interval
from extension_transport import E, fresh, dst
from scipy import stats
from collections import defaultdict
import numpy as np

D = E / "hidden"


def test_bounds(x):
    check(len(x) == 12 and np.isfinite(x).all(), "incomplete primary")
    avg = float(np.mean(x))
    half = float(stats.t.ppf(0.95, 11) * stats.sem(x))
    return dict(**interval(x), lower95=avg - half, upper95=avg + half)


def summarize():
    token = sha(D / "manifest.json")
    for k, v in read(D / "manifest.json")["files"].items():
        check(sha(ROOT / k) == v, "source " + k)
    rows = []
    effects = []
    summaries = []
    flags = []
    arm = defaultdict(list)
    for seed in fresh:
        hist = read(dst / f"{seed}.json")
        for src in ("hidden", "absent"):
            identities = set()
            for mode in ("clean", "positive", "negative"):
                rec = read(D / src / mode / f"{seed}.json")
                check(
                    (seed, src, mode, token)
                    == tuple(rec[k] for k in ("seed", "source", "mode", "lock")),
                    "identity",
                )
                check(
                    hist["selected_hash"] == rec["selected_hash"]
                    and hist["used"] == rec["diagnostics"]["used"]
                    and rec["peak"] <= 8 + 1e-9,
                    "selection or cap",
                )
                identities.add((rec["world"], rec["reference"], rec["trace"]))
                if rec["diagnostics"]["failure_rate"] > 0:
                    flags.append([seed, src, mode])
                for clock in ("live", "reconstructed"):
                    sub = rec["detections"][clock]
                    score = rec["scores"][clock]
                    check(abs(score["rmse"] ** 2 * score["n"] - score["sse"]) < 1e-6, "rmse")
                    for scope in ("footprint", "global_grid", "supported"):
                        twin = sub["twin"][scope]
                        if scope != "supported":
                            actual = score if scope == "global_grid" else score["local"]
                            check(
                                all(actual[k] == twin[k] for k in ("events", "tp", "fp", "n")),
                                "clock mismatch",
                            )
                        for method in ("twin", "alarm", "union", "support", "reachable"):
                            m = sub[method][scope]
                            check(
                                m["n"] == twin["n"] and m["events"] == twin["events"],
                                "support mismatch",
                            )
                            for k in ("tp", "fp"):
                                check(
                                    sub["union"][scope][k] >= m[k]
                                    if method in ("alarm", "twin")
                                    else True,
                                    "union",
                                )
                            if method == "twin":
                                check(m["tp"] <= sub["reachable"][scope]["tp"], "cap")
                            first = sub[method]["first_hit"] if scope == "footprint" else None
                            row = dict(
                                seed=seed,
                                source=src,
                                mode=mode,
                                clock=clock,
                                scope=scope,
                                method=method,
                                **m,
                                first_hit=first,
                                delay_from_injection=first
                                - 336
                                + (6 if clock == "reconstructed" else 0)
                                if first is not None and src == "hidden"
                                else None,
                                rmse=(score if scope == "global_grid" else score["local"])["rmse"]
                                if method == "twin" and scope != "supported"
                                else None,
                            )
                            rows.append(row)
                            arm[src, mode, clock, scope, method].append(row)
                        add = sub["union"][scope]
                        effects.append(
                            dict(
                                seed=seed,
                                source=src,
                                mode=mode,
                                clock=clock,
                                scope=scope,
                                **{
                                    k: add[k] - twin[k] if twin[k] is not None else None
                                    for k in ["recall", "fpr", "tp", "fp"]
                                },
                            )
                        )
            check(len(identities) == 1, "intervention pairing")
    for (src, mode, clock, scope, method), group in arm.items():
        for metric in [
            "recall",
            "fpr",
            "precision",
            "delay_from_injection",
            "rmse",
            "flagged_hours",
        ]:
            vals = [r[metric] for r in group]
            if all(v is None for v in vals):
                continue
            summaries.append(
                dict(
                    source=src,
                    mode=mode,
                    clock=clock,
                    scope=scope,
                    method=method,
                    metric=metric,
                    **interval(vals),
                    **{k: sum(r[k] for r in group) for k in ["events", "tp", "fp"]},
                )
            )

    def values(src, mode, scope, key):
        return [
            r[key]
            for r in effects
            if (r["source"], r["mode"], r["clock"], r["scope"]) == (src, mode, "live", scope)
        ]

    x = values("hidden", "clean", "footprint", "recall")
    increase = test_bounds(x)
    wins = sum(v > 0 for v in x)
    nz = sum(v != 0 for v in x)
    p = float(stats.binomtest(wins, nz, alternative="greater").pvalue) if nz else 1.0
    false = {
        m: test_bounds(values("absent", m, "global_grid", "fpr"))
        for m in ["clean", "negative", "positive"]
    }
    valid = not any((s == "hidden" and m == "clean") or s == "absent" for _, s, m in flags)
    decision = (
        valid
        and p < 0.05
        and increase["lower95"] > 0
        and increase["mean"] >= 0.2
        and all(v["upper95"] < 0.002 for v in false.values())
    )
    result = dict(
        worlds=12,
        positive_pairs=wins,
        nonzero=nz,
        p_sign=p,
        live_gain=increase,
        added_fpr=false,
        solver_flags=flags,
        decision=bool(decision),
    )
    save(D / "primary.json", result)
    table(D / "worlds.csv", rows)
    table(D / "summary.csv", summaries)
    table(D / "paired.csv", effects)
    print(result)


if __name__ == "__main__":
    summarize()
