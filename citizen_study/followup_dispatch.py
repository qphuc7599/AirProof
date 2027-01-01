"""Windows worker entry points and clean migration of nominal cache outputs."""

from common import check, read, sha, ROOT, HERE
from followup_transport import base, fresh, configure, prior
from concurrent.futures import ProcessPoolExecutor
import psutil, sys


def transport(args):
    configure()
    prior.tr.job(args)


def core(args):
    configure()
    prior.job(args)


if __name__ == "__main__":
    configure()
    stage = sys.argv[1]
    check(stage in ("transport", "core"), "unknown stage")
    folder = base / stage
    manifest = folder / "manifest.json"
    for file, digest in read(manifest)["files"].items():
        check(sha(ROOT / file) == digest, "locked dependency changed: " + file)
    token = sha(manifest)
    if stage == "transport":
        # Existing Windows-spawned transport used the registered engine and
        # token. Adopt the identically computed outputs from its default folder.
        for seed in fresh:
            original = HERE / "event/transport" / f"{seed}.json"
            if original.exists():
                p = ROOT / "build/event_selection" / f"{seed}.npz"
                row = read(original)
                check(
                    row["seed"] == seed and row["lock"] == token and row["cache_sha256"] == sha(p),
                    "Cannot recover transport without verified original",
                )
                prior.et.cache.mkdir(exist_ok=True, parents=True)
                p.replace(prior.et.cache / p.name)
                original.replace(folder / original.name)
    n = int(sys.argv[2])
    if n:
        check(psutil.virtual_memory().available / 2**30 > 3 + 1.4 * n, "worker memory")
        with ProcessPoolExecutor(max_workers=n) as pool:
            list(pool.map(transport if stage == "transport" else core, [(s, token) for s in fresh]))
