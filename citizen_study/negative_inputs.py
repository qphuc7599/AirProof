"""Isolated, spawn-safe paired transport and AP caches for the negative study."""

from common import check, read, sha, ROOT, HERE
from followup_transport import prior
from concurrent.futures import ProcessPoolExecutor
import psutil, sys

base = HERE / "negative"
design = read(base / "transport_design.json")
fresh = design["fresh"]
check(
    len(set(fresh)) == 12
    and read(base / "seed_check.json")["seeds"] == [design["smoke_seed"], *fresh]
    and not set(fresh).intersection(read(HERE / "followup/transport_design.json")["fresh"]),
    "seed registry",
)


def configure():
    et = prior.et
    et.base, et.plan, et.fresh = base, design, fresh
    et.folder = base / "transport"
    et.cache = ROOT / "build/negative_selection"
    prior.tr.dst, prior.tr.cache = et.folder, et.cache
    prior.dest, prior.cache = base / "core", ROOT / "build/negative_core"


def worker(args):
    stage, seed, token = args
    configure()
    if stage == "core":
        prior.h.modes = {"negative": -12}
    (prior.tr.job if stage == "transport" else prior.job)((seed, token))


def seal(stage):
    check(stage in ("transport", "core"), "stage")
    configure()
    extra = dict(seeds=fresh, study="Independent S2 and S15 negative study", stage=stage)
    if stage == "core":
        extra["transport"] = sha(base / "transport/manifest.json")
    return prior.tr.seal(
        base / stage,
        extra,
        [
            "negative_inputs.py",
            "followup_transport.py",
            "event_inputs.py",
            "event_transport.py",
            "hidden.py",
            "negative/transport_design.json",
            "negative/seed_check.json",
            "entrant/transport_design.json",
            "followup/transport_design.json",
        ],
    )


if __name__ == "__main__":
    configure()
    stage = sys.argv[1]
    if stage == "smoke":
        prior.et.main()
    else:
        token = seal(stage)
        n = int(sys.argv[2])
        if n:
            check(
                psutil.virtual_memory().available / 2**30
                > 3 + (1.35 if stage == "transport" else 1.05) * n,
                "memory",
            )
            with ProcessPoolExecutor(max_workers=n) as pool:
                list(pool.map(worker, [(stage, seed, token) for seed in fresh]))
