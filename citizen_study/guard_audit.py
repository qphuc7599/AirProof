"""Replay saved decisions with an independent predicate. No fitting, raw data or labels."""

from common import HERE, ROOT, check, sha, read
from followup_field import dictionary
from scoring import digest
from collections import Counter
import numpy as np

base = HERE / "guard"


def reconstruct(rows, op):
    shapes, bank = dictionary(True, tuple(op))
    out = np.zeros((624, 1024))
    last = -1
    for d in rows:
        (
            i,
            _,
            cross,
            total,
            bad,
            severe,
            support,
            cells,
            fresh,
            _,
            area,
            age,
            amp,
            y,
            x,
            k,
            rank,
            ext,
            conflict,
            bias,
            shared,
            loo,
        ) = d[:22]
        check(len(d) in (22, 27), "trace width")
        factor = 1.0
        guarded = len(d) == 27
        if guarded:
            witnesses, start, falling, factor, rise = d[22:]
            check(
                0 <= start <= i
                and 0 <= rise <= i
                and 0 <= factor <= 1
                and witnesses >= 0
                and falling in (0, 1),
                "guard",
            )
        h, w = shapes[k]
        check(
            last < i < 624
            and 0 <= y <= 32 - h
            and 0 <= x <= 32 - w
            and h * w == area
            and 0 <= amp <= 8
            and 0 < age <= 32,
            "trace",
        )
        last = i
        if (
            total <= 36
            or ext < 25
            or severe
            or bad > support // 10
            or conflict
            or support < 2
            or cells < 2
            or fresh > 3
            or rank < 26
        ):
            continue
        if guarded and witnesses == 0:
            continue
        if cross < 4:
            small = area <= 12 and not bias and (shared >= 4 or loo > 36)
            large = guarded and area > 12 and not falling and shared >= 4 and loo > 36
            if rank < 45 or not (small or large):
                continue
        r = np.arange(max(0, y - 18), min(32, y + 19))
        c = np.arange(max(0, x - 18), min(32, x + 19))
        out[i].reshape(32, 32)[np.ix_(r, c)] = factor * np.minimum(
            36, amp * bank[k, age][np.ix_(r - y + 24, c - x + 24)]
        )
    return out


def main():
    old = HERE / "adaptive"
    for p, h in read(old / "checksums.json").items():
        check(sha(ROOT / p) == h, p)
    p = read(HERE / "negative/preservation.json")
    check(p["detector"] == sha(HERE / "negative_field.py"), "route version")
    labels = set()
    for entry in p["cases"]:
        path = old / "results" / entry["case"] / f"{entry['seed']}.json"
        labels.add((entry["seed"], entry["case"], entry["clock"]))
        check(
            entry["original"] == sha(path)
            and not entry["changed_route"]
            and entry["field"] == read(path)["clock"][entry["clock"]]["hashes"]["sparse"],
            "preservation",
        )
    check(len(labels) == 384, "historical coverage")
    manifest = read(base / "results/manifest.json")
    counts = Counter()
    for case in manifest["cases"]:
        for s in manifest["seeds"]:
            job = read(base / "results" / case / f"{s}.json")
            for clock, v in job["clock"].items():
                route = {i for i, x in v["offsets"] if 8 <= x <= 20}
                check(
                    len(route) == len(v["offsets"]) and all(0 <= i < 624 for i in route), "offset"
                )
                onset = {"shift_first": 282, "cluster_first": 294}.get(
                    case.removeprefix("estimated_"), 288
                )
                counts["switches_before_offset"] += sum(i < onset for i in route)
                check(all((len(d) == 27) == (d[0] in route) for d in v["guard"]), "trace/offset")
                check(len(v["scores"]) == (11 if job["ap"] else 10), "methods")
                for method in ("sparse", "profile", "guard"):
                    arr = reconstruct(v[method], job["stencil"])
                    check(digest(arr) == v["hashes"][method], "array")
                    counts["arrays"] += 1
                    if method == "sparse":
                        prev = arr
                    else:
                        same = np.ones(624, bool)
                        same[list(route)] = False
                        check(np.array_equal(prev[same], arr[same]), "routing")
                if case.removeprefix("estimated_") in (
                    "hidden_clean",
                    "hidden_positive",
                    "absent_positive",
                    "cluster",
                    "large_bias",
                    "combined",
                ):
                    counts["controls"] += 1
                    counts["changed_controls"] += int(not np.array_equal(prev, arr))
    hist = read(base / "historical.json")
    check(
        [r["seed"] for r in hist] == read(old / "transport_design.json")["fresh"], "history seeds"
    )
    for r in hist:
        path = old / "results/hidden_negative" / f"{r['seed']}.json"
        check(r["original"] == sha(path), "old inputs")
        job = read(path)
        for clock, v in r["clocks"].items():
            old_inc = reconstruct(job["clock"][clock]["proposals"], job["stencil"])
            inc = reconstruct(v["repaired"], job["stencil"])
            old_inc[v["route"]] = inc[v["route"]]
            check(digest(old_inc) == v["increment"], "historical increment")
            counts["historical"] += 1
    check(
        counts["arrays"] == 1584 and counts["controls"] == 288 and counts["historical"] == 24,
        "matrix",
    )
    print(dict(counts))
    if (base / "checksums.json").exists():
        for path, h in read(base / "checksums.json").items():
            check(sha(ROOT / path) == h, path)


if __name__ == "__main__":
    main()
