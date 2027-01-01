"""Start fresh matched AP jobs without touching the historical estimator or scores."""

from common import check, sha
from followup_transport import prior, configure, base, fresh
from concurrent.futures import ProcessPoolExecutor
import psutil, sys

if __name__ == "__main__":
    configure()
    token = prior.tr.seal(
        prior.dest,
        dict(
            seeds=fresh,
            transport=sha(base / "transport/manifest.json"),
            role="Fresh AP S2 matched six cases. Frozen source, masks, solver and parameterization.",
        ),
        [
            "followup_inputs.py",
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
        check(psutil.virtual_memory().available / 2**30 > 3 + 1.15 * n, "worker memory")
        with ProcessPoolExecutor(max_workers=n) as pool:
            list(pool.map(prior.job, [(s, token) for s in fresh]))
