"""Export complete paired results from compact per-world sufficient statistics."""

from common import HERE, H, ROOT, sha, read, check, save, identity
from collections import defaultdict
import sys, csv, math
import numpy as np
from scipy import stats

plan = read(HERE / "protocol.json")
E = HERE / "evidence"


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def interval(x):
    x = [v for v in x if v is not None]
    n = len(x)
    if n == 0:
        return dict(n=0, mean=None, low=None, high=None)
    mean = float(np.mean(x))
    half = float(stats.t.ppf(0.975, n - 1) * stats.sem(x)) if n > 1 else None
    return dict(
        n=n, mean=mean, low=mean - half if n > 1 else None, high=mean + half if n > 1 else None
    )


def primary(a, b, valid):
    d = np.array(a) - np.array(b)
    check(d.shape == (12,) and np.isfinite(d).all(), "primary matrix")
    se = float(stats.sem(d))
    avg = float(d.mean())
    upper = float(avg + stats.t.ppf(0.95, 11) * se) if se else None
    p = float(stats.t.cdf(avg / se, 11)) if se else None
    if se:
        check(abs(p - stats.ttest_rel(a, b, alternative="less").pvalue) < 1e-12, "test replication")
    wins = int((d < 0).sum())
    nz = int((d != 0).sum())
    return dict(
        **interval(d),
        primary="reconstructed 1024 minus same-capacity drop",
        df=11,
        upper95=upper,
        p_less=p,
        wins=wins,
        nonzero=nz,
        sign_p_descriptive=float(stats.binomtest(wins, nz, alternative="greater").pvalue)
        if nz
        else None,
        reduction_pct=100 * (1 - np.mean(a) / np.mean(b)),
        decision=bool(upper < 0 and p < 0.05) if valid and se else None,
    )


def collect(stage):
    folder = E / stage
    manifest = read(folder / "manifest.json")
    for k, v in manifest["files"].items():
        check(sha(ROOT / k) == v, k)
    token = sha(folder / "manifest.json")
    stress = stage == "S3"
    seeds = plan["S3_seeds" if stress else "joint_seeds"]
    check(seeds == manifest["seeds"], "seeds")
    arms = ["512", "1024", "2048", "drop", "public"] if stress else list("abcd")
    conditions = ["stress"] if stress else list(plan[stage])
    rows = []
    for cond in conditions:
        src = folder if stress else folder / cond
        check(
            {p.stem for p in src.glob("[0-9]*.json")} == set(map(str, seeds)), "incomplete worlds"
        )
        for seed in seeds:
            j = read(src / f"{seed}.json")
            check(
                j["lock"] == token and j["seed"] == seed and (stress or j["condition"] == cond),
                "identity",
            )
            if stress:
                groups = {"clean": j["arms"]}
                a = j["arms"]
                check(
                    a["drop"]["metrics"] == a["512"]["metrics"]
                    and a["drop"]["used"] == a["512"]["used"] == a["512"]["delivered"] == 0
                    and a["drop"]["stream"] == a["1024"]["stream"],
                    "drop mismatch",
                )
                check(
                    all(
                        a[k]["used"] == a[k]["selected"] and a[k]["capacity"] == int(k)
                        for k in ["512", "1024", "2048"]
                    ),
                    "stress arm",
                )
            else:
                groups = j["arms"]
                check(set(groups) == {"severe_clean", "severe_hotspot"}, "physical cells")
                h = read(E / "transport" / f"{seed}.json")
                check(all(h[k] == v for k, v in j["transport"].items()), "transport join")
                for cell, a in groups.items():
                    old = read(H / "jobs" / str(seed) / cell / "result.json")
                    check(
                        old["selected_hash"] == h["selected_hash"]
                        and old["trace_hash"] == h["trace"]
                        and a["a"]["used"] == a["b"]["used"] == 0
                        and a["c"]["used"] == a["d"]["used"] == old["selected_count"],
                        "arm isolation",
                    )
                    check(a["d"]["residual_max"] == 0, "double forcing")
            for cell, methods in groups.items():
                check(set(methods) == set(arms), "missing method")
                for clock in ["live", "reconstructed"]:
                    ref = methods[arms[0]]["metrics"][clock]
                    for arm in arms:
                        a = methods[arm]
                        t = a if stress else j["transport"]
                        r = a["metrics"][clock]
                        check(
                            r["n"] == 638976
                            and r["threshold"] == ref["threshold"]
                            and r["events"] == ref["events"],
                            "support",
                        )
                        for scope in ["all", "local", "outside"] if cond == "hidden" else ["all"]:
                            m = r if scope == "all" else r[scope]
                            n = m["n"]
                            pos = m["events"]
                            check(
                                n == {"all": 638976, "local": 384, "outside": 638592}[scope]
                                and 0 <= m["tp"] <= pos
                                and 0 <= m["fp"] <= n - pos,
                                "counts",
                            )
                            check(
                                m["recall"] == (m["tp"] / pos if pos else None)
                                and m["fpr"] == (m["fp"] / (n - pos) if n != pos else None)
                                and abs(m["rmse"] - math.sqrt(m["sse"] / n)) < 1e-12,
                                "recompute",
                            )
                            rows.append(
                                dict(
                                    condition=cond,
                                    cell=cell,
                                    clock=clock,
                                    scope=scope,
                                    arm=arm,
                                    seed=seed,
                                    eligible=t.get("eligible", t.get("generated")),
                                    timely=t.get("timely"),
                                    selected=t.get("selected"),
                                    used=a["used"],
                                    delivery=t.get("delivery"),
                                    failure=a["failure_rate"],
                                    **{
                                        k: m[k]
                                        for k in [
                                            "n",
                                            "sse",
                                            "rmse",
                                            "threshold",
                                            "events",
                                            "tp",
                                            "fp",
                                            "recall",
                                            "fpr",
                                        ]
                                    },
                                )
                            )
    return rows, arms


def export(stage):
    rows, arms = collect(stage)
    folder = E / stage
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[tuple(r[k] for k in ("condition", "cell", "clock", "scope"))][r["arm"]].append(r)
    paired = []
    summaries = []
    diffs = []
    for key, G in groups.items():
        header = dict(zip(["condition", "cell", "clock", "scope"], key))
        for arm, R in G.items():
            check(len(R) == 12, "world count")
            for metric in ("rmse", "recall", "fpr", "delivery"):
                x = [r[metric] for r in R]
                if not any(v is not None for v in x) and metric == "delivery":
                    continue
                summaries.append(
                    dict(
                        **header,
                        arm=arm,
                        metric=metric,
                        **interval(x),
                        events=sum(r["events"] for r in R),
                        tp=sum(r["tp"] for r in R),
                        fp=sum(r["fp"] for r in R),
                        failed_worlds=sum(r["failure"] > 0 for r in R),
                    )
                )
        comparisons = (
            [("1024", "drop"), ("1024", "512"), ("2048", "512"), ("1024", "public")]
            if stage == "S3"
            else [("c", "b"), ("c", "a"), ("d", "a")]
        )
        for first, second in comparisons:
            A, B = G[first], G[second]
            for metric in ["rmse", "recall", "fpr"]:
                label = dict(**header, contrast=first + "-" + second, metric=metric)
                x = []
                for a, b in zip(A, B, strict=True):
                    check(a["seed"] == b["seed"] and a["events"] == b["events"], "pairing")
                    diff = a[metric] - b[metric] if None not in (a[metric], b[metric]) else None
                    paired.append(
                        dict(
                            **label,
                            seed=a["seed"],
                            first=a[metric],
                            second=b[metric],
                            difference=diff,
                        )
                    )
                    x.append(diff)
                diffs.append(
                    dict(
                        **label,
                        **interval(x),
                        first_better=sum(
                            (d > 0 if metric == "recall" else d < 0) for d in x if d is not None
                        ),
                    )
                )
        if stage == "S3" and key[2] == "reconstructed":
            A, B = G["1024"], G["drop"]
            decision = primary(
                [a["rmse"] for a in A],
                [b["rmse"] for b in B],
                all(r["failure"] == 0 for r in A + B),
            )
            save(folder / "primary.json", decision)
            print(decision)
    table(folder / "worlds.csv", rows)
    table(folder / "paired.csv", paired)
    table(folder / "summary.csv", summaries)
    table(folder / "contrasts.csv", diffs)
    print(
        stage,
        len(rows),
        "scores",
        len(paired),
        "paired differences",
        sum(r["failure"] > 0 for r in rows),
        "flagged scores",
    )
    save(
        folder / "checksums.json",
        identity([p for p in folder.rglob("*") if p.is_file() and p.name != "checksums.json"]),
    )


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        export(stage)
