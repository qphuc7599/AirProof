"""Independent checks of timing, aggregate counts, registration and paired decisions."""

import csv
import math
import sys
from collections import Counter
from statistics import mean, stdev

from scipy.stats import t

from common import HERE, ROOT, check, read, sha

AREAS = ("local", "grid")
HOURS = {
    "small": 162,
    "wide": 750,
    "rectangle": 396,
    "small_unseen": 96,
    "intermittent_unseen": 144,
}
CLOCKS = {"live": 0, "reconstructed": 6}


def close(a, b):
    if a is None:
        check(b in ("", None), "unsupported")
    else:
        check(math.isclose(a, float(b), rel_tol=1e-10, abs_tol=1e-10), f"{a} versus {b}")


def rows(path):
    with path.open(encoding="utf8") as f:
        yield from csv.DictReader(f)


def key(r):
    return tuple(r[k] for k in ("case", "clock", "region", "method"))


def compare(folder):
    path = HERE / folder
    out = path / "results"
    m = read(out / "manifest.json")
    seeds = m["seeds"]
    check(len(set(seeds)) == 12 and len(set(m["cases"])) == 16, "matrix")
    check(seeds == read(path / "transport_design.json")["fresh"], "registered worlds")
    check(
        read(path / "design.json")["rules"]
        == {"scan": 9, "cross": 4, "b": 1, "external": 1, "strict_witnesses": True},
        "rules",
    )
    for name in ("transport", "core", "results"):
        manifest = path / name / "manifest.json"
        for f, digest in read(manifest)["files"].items():
            check(sha(ROOT / f) == digest, f)
        if name != "results":
            check(sha(manifest) == m[name], "parent")
    for f, digest in read(path / "checksums.json").items():
        check(sha(ROOT / f) == digest, f)
    changes = Counter()
    per_case = {}
    data = {(*key(r), int(r["seed"])): r for r in rows(out / "worlds.csv")}
    check(len(data) == 12 * 4 * (6 * 25 + 10 * 22), "world row count")
    for seed in seeds:
        trace = read(path / "transport" / f"{seed}.json")
        check(
            trace["same_epoch"] <= trace["used"] <= trace["timely"] <= trace["eligible"],
            "trace support",
        )
        jobs = {case: read(out / case / f"{seed}.json") for case in m["cases"]}
        check(len({j["threshold"] for j in jobs.values()}) == 1, "prefix drift")
        check(
            len({j["background"] for c, j in jobs.items() if not c.startswith("estimated")}) == 1,
            "nominal background",
        )
        for prefix in ("hidden", "absent"):
            clean = jobs[prefix + "_clean"]
            estimated = jobs["estimated_" + prefix]
            check(
                (clean["world"], clean["payload"]) == (estimated["world"], estimated["payload"]),
                "estimated data",
            )
            for mode in ("clean", "positive", "negative"):
                c = prefix + "_" + mode
                r = jobs[c]
                dep = path / "core" / prefix / mode / f"{seed}.json"
                info = read(dep)
                check(
                    sha(dep) == r["ap"]
                    and info["world"] == clean["world"] == r["world"]
                    and info["readings"] == r["payload"]
                    and info["seed"] == seed
                    and info["source"] == prefix
                    and info["mode"] == mode
                    and info["selected_hash"] == trace["selected_hash"]
                    and info["trace"] == trace["trace"],
                    "AP matching",
                )
                for clock in CLOCKS:
                    ap = info["scores"][clock]
                    close(r["threshold"], ap["threshold"])
                    for area in AREAS:
                        target = ap if area == "grid" else ap["local"]
                        for metric in ("tp", "fp", "events", "sse", "n"):
                            close(target[metric], data[c, clock, area, "AP", seed][metric])
        for case, j in jobs.items():
            check(
                j["lock"] == sha(out / "manifest.json") and set(j["clock"]) == set(CLOCKS),
                "job lock",
            )
            check(
                j["transport"] == trace["trace"] and j["selection"] == trace["selected_hash"],
                "support",
            )
            for clock, lag in CLOCKS.items():
                scores = j["clock"][clock]["scores"]
                proposals = j["clock"][clock]["proposals"]
                check(len({item[0] for item in proposals}) == len(proposals), "duplicate proposal")
                for item in proposals:
                    now, anchor, scan, cross, ext, total, wit, passed = item[:8]
                    check(0 <= now < 624 and 0 <= anchor < 1024 and scan >= 9, "proposal")
                    common = cross >= 4 and total > 12
                    check(not wit or (common and ext >= 1), "witness")
                    check(passed == (wit and total > 36 and ext >= 25), "margin")
                    if folder == "entrant":
                        legacy, old_w, old_m, added = item[8:]
                        check(old_m == (old_w and total > 36 and legacy >= 25), "legacy margin")
                        check(not old_w or (common and legacy >= 1), "legacy witness")
                        check(
                            added > 0 or (legacy == ext and old_w == wit and old_m == passed),
                            "decision without new evidence",
                        )
                        changes[clock, "with_entry"] += int(added > 0)
                        changes[clock, "enabled"] += int(passed and not old_m)
                        changes[clock, "disabled"] += int(old_m and not passed)
                        counter = per_case.setdefault((case, clock), Counter())
                        counter["enabled"] += int(passed and not old_m)
                        counter["disabled"] += int(old_m and not passed)
                for area in AREAS:
                    size = 638976 if area == "grid" else HOURS.get(case, 384)
                    for method, values in scores.items():
                        r = values[area]
                        x = data[case, clock, area, method, seed]
                        check(
                            r["n"] == size
                            and (r["tp"] == 0)
                            == (r["first"] is None)
                            == (r["since_event"] is None),
                            "delay support",
                        )
                        for metric in ("first", "since_event"):
                            d = r[metric]
                            close(None if d is None else d + lag, x[metric])
                        if r["tp"]:
                            check(0 <= r["since_event"] <= r["first"] < 624, "latency")
                        close(r["hours"], x["hours"])
                        if method.endswith("_alarm") and method != "F_alarm" and "AP" in scores:
                            field = method.removesuffix("_alarm")
                            for k in ("tp", "fp"):
                                check(
                                    scores[field][area][k]
                                    == scores["AP"][area][k] + scores[field + "_new"][area][k],
                                    "threshold union",
                                )
    n = 0
    for r in rows(out / "contrasts.csv"):
        case, clock, region, method = key(r)
        values = []
        for seed in seeds:
            a, b = (
                data[case, clock, region, k, seed][r["metric"]] for k in (method, r["reference"])
            )
            if a and b:
                values.append(float(a) - float(b))
        n += 1
        close(len(values), r["n_world"])
        close(mean(values), r["mean"])
        if len(values) > 1:
            half = t.ppf(0.975, len(values) - 1) * stdev(values) / math.sqrt(len(values))
            close(mean(values) - half, r["low"])
            close(mean(values) + half, r["high"])
    print(folder, len(data), "scores and", n, "paired summaries checked")
    if changes:
        print(dict(changes))
        print("live changes by case", {c: dict(s) for (c, k), s in per_case.items() if k == "live"})
    return seeds


if __name__ == "__main__":
    known = set()
    for f, k in (
        ("protocol.json", "S3_seeds"),
        ("protocol.json", "joint_seeds"),
        ("extension/design.json", "fresh"),
        ("extension/confirmation/design.json", "fresh"),
        ("event/transport_design.json", "fresh"),
    ):
        known.update(read(HERE / f)[k])
    for folder in sys.argv[1:] or ["followup", "entrant"]:
        seeds = compare(folder)
        check(not known.intersection(seeds), "overlap")
        known.update(seeds)
