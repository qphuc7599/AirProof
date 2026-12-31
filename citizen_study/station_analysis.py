"""Matched contrasts. Previous outcomes are joined by content, not rerun."""

from station_control import archive, cases, positive, dst, j
from common import read, save, check, sha, ROOT
from analysis import interval, table
from collections import defaultdict
import math


def report():
    manifest = read(dst / "manifest.json")
    token = sha(dst / "manifest.json")
    for k, v in manifest["files"].items():
        check(sha(ROOT / k) == v, "dependency " + k)
    rows = []
    paired = []
    summary = []
    effects = []
    flags = []
    reused = 0
    for cond in cases:
        metrics = defaultdict(list)
        for seed in j.seeds:
            r = read(dst / cond / f"{seed}.json")
            check((r["lock"], r["condition"], r["seed"]) == (token, cond, seed), "job mismatch")
            h = read(archive / "transport" / f"{seed}.json")
            check(
                h["trace"] == r["trace"] and h["selected_hash"] == r["selected_hash"],
                "transport mismatch",
            )
            methods = r["arms"].copy()
            if cond not in positive:
                past = archive / ("S1" if cond == "oracle" else "S2") / cond / f"{seed}.json"
                check(sha(past) == r["reused"], "historical mismatch")
                z = read(past)["arms"]
                methods.update(z["severe_clean"])
                methods.update({k + "_negative": z["severe_hotspot"][k] for k in ("c", "d")})
                reused += 1
            check(set(methods) == set("abcdefg") | {"c_negative", "d_negative"}, "arms")
            for key, a in methods.items():
                check(
                    a["used"] == (0 if key in ("a", "b", "e", "f") else h["selected"]),
                    "record counts",
                )
                if a["failure_rate"] > 0:
                    flags.append([cond, seed, key, a["failure_rate"]])
            for clock in ("live", "reconstructed"):
                for area in ["all", "local"] if cond == "hidden" else ["all"]:

                    def score(k):
                        m = methods[k]["metrics"][clock]
                        return m if area == "all" else m["local"]

                    for name, item in methods.items():
                        m = score(name)
                        check(
                            m["events"] == score("a")["events"]
                            and m["threshold"] == score("a")["threshold"]
                            and m["n"] == (638976 if area == "all" else 384),
                            "scoring mask",
                        )
                        check(math.isclose(m["rmse"] ** 2 * m["n"], m["sse"], rel_tol=1e-12), "sse")
                        check(
                            m["recall"] == (m["tp"] / m["events"] if m["events"] else None)
                            and m["fpr"]
                            == (m["fp"] / (m["n"] - m["events"]) if m["events"] < m["n"] else None),
                            "detection",
                        )
                        rows.append(
                            dict(
                                condition=cond,
                                seed=seed,
                                clock=clock,
                                area=area,
                                arm=name,
                                used=item["used"],
                                failure=item["failure_rate"],
                                historical=name not in r["arms"],
                                **{
                                    k: m[k]
                                    for k in [
                                        "rmse",
                                        "sse",
                                        "n",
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
                        for kind in ("rmse", "recall", "fpr"):
                            metrics[clock, area, name, kind, False].append(m[kind])
                    for contrast in (
                        "c-e",
                        "g-f",
                        "g-e",
                        "e-a",
                        "c-b",
                        "d-a",
                        "c-a",
                        "c_negative-b",
                        "d_negative-a",
                        "c_negative-e",
                    ):
                        left, right = contrast.split("-")
                        for kind in ("rmse", "recall", "fpr"):
                            x, y = score(left)[kind], score(right)[kind]
                            diff = x - y if None not in (x, y) else None
                            paired.append(
                                dict(
                                    condition=cond,
                                    seed=seed,
                                    clock=clock,
                                    area=area,
                                    contrast=contrast,
                                    metric=kind,
                                    first=x,
                                    second=y,
                                    difference=diff,
                                )
                            )
                            metrics[clock, area, contrast, kind, True].append(diff)
        for (clock, area, name, kind, paired_flag), values in metrics.items():
            check(len(values) == 12, "world count")
            row = dict(
                condition=cond, clock=clock, area=area, name=name, metric=kind, **interval(values)
            )
            if paired_flag:
                effects.append(
                    dict(
                        **row,
                        better=sum(
                            (v > 0 if kind == "recall" else v < 0) for v in values if v is not None
                        ),
                    )
                )
            else:
                summary.append(row)
    check(reused == 72 and len(rows) == 2160 and len(paired) == 7200, "incomplete execution")
    table(dst / "worlds.csv", rows)
    table(dst / "paired.csv", paired)
    table(dst / "summary.csv", summary)
    table(dst / "contrasts.csv", effects)
    save(
        dst / "completion.json",
        dict(
            jobs=108, historical_joins=reused, rows=len(rows), differences=len(paired), flags=flags
        ),
    )
    print(len(rows), len(paired), flags)


if __name__ == "__main__":
    report()
