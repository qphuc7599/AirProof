"""Reuse the registered transport engine with an isolated namespace."""

from common import check, read, ROOT, HERE
import event_inputs as prior

base = HERE / "followup"
design = read(base / "transport_design.json")
fresh = design["fresh"]
check(
    len(set(fresh)) == 12 and not set(fresh).intersection(prior.et.fresh),
    "overlap with prior event study",
)


def configure():
    prior.et.base = base
    prior.et.plan = design
    prior.et.fresh = fresh
    prior.et.folder = base / "transport"
    prior.et.cache = ROOT / "build/followup_selection"
    prior.tr.dst, prior.tr.cache = prior.et.folder, prior.et.cache
    prior.dest, prior.cache = base / "core", ROOT / "build/followup_core"


if __name__ == "__main__":
    configure()
    check(
        read(base / "seed_check.json")["seeds"] == [design["smoke_seed"], *fresh], "seed registry"
    )
    if __import__("sys").argv[1] == "smoke":
        prior.et.main()
    else:
        from concurrent.futures import ProcessPoolExecutor
        import psutil, sys

        token = prior.tr.seal(
            prior.et.folder,
            dict(seeds=fresh),
            [
                "followup_transport.py",
                "event_inputs.py",
                "event_transport.py",
                "hidden.py",
                "followup/transport_design.json",
                "followup/seed_check.json",
            ],
        )
        n = int(sys.argv[1])
        if n:
            check(psutil.virtual_memory().available / 2**30 > 3 + 1.45 * n, "worker memory")
            with ProcessPoolExecutor(max_workers=n) as pool:
                list(pool.map(prior.tr.job, [(s, token) for s in fresh]))
