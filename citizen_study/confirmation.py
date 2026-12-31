"""Separate process for the independently registered follow-up. Use the same joint engine."""

import extension_transport as tr
import hidden as h
import hidden_analysis as analysis
from common import check, read, sha, ROOT
from concurrent.futures import ProcessPoolExecutor
from corroboration import confirm
import sys
import numpy as np

prior = tr.fresh
dest = tr.E / "confirmation"
plan = read(dest / "design.json")
seeds = plan["fresh"]
check(
    len(set(seeds)) == 12
    and not set(seeds) & set(prior + tr.seeds)
    and read(dest / "seed_check.json")["seeds"] == [plan["smoke_seed"], *seeds],
    "overlap",
)
tr.E = dest
tr.dst = h.dst = analysis.dst = dest / "transport"
tr.cache = h.cache = ROOT / "build" / "confirmation_selection"
h.folder = analysis.D = dest / "hidden"
analysis.fresh = seeds
initial_monitor = h.monitor
base_assess = h.assess
original = None


def both(public, items, arrivals):
    global original
    original, s = initial_monitor(public, items, arrivals)
    revised, other = confirm(public, items, arrivals)
    check(np.array_equal(s, other) and not (revised & ~original).any(), "alarm subset")
    return revised, s


def assess(truth, public, pair, flags, support, foot):
    primary = base_assess(truth, public, pair, flags, support, foot)
    comparison = base_assess(truth, public, pair, original, support, foot)
    for clock in primary:
        for k in ["union", "alarm"]:
            primary[clock]["first_" + k] = comparison[clock][k]
    return primary


h.monitor = both
h.assess = assess


def main(stage, workers):
    if stage == "report":
        analysis.summarize()
        return
    common = [
        "confirmation.py",
        "corroboration.py",
        "monitor.py",
        "hidden.py",
        "hidden_analysis.py",
        "analysis.py",
    ]
    token = tr.seal(tr.dst, dict(seeds=seeds), common)
    if stage == "transport":
        run = tr.job
    elif stage == "hidden":
        token = tr.seal(
            h.folder, dict(seeds=seeds, transport=sha(tr.dst / "manifest.json")), common
        )
        run = h.one
    else:
        raise ValueError(stage)
    if workers:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run, [(s, token) for s in seeds]))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
