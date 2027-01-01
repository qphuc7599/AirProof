"""Paired fresh S2 negative-offset validation on a single locked transport per seed."""

from common import check, read, save, sha
from guard_inputs import configure, base, prior, fresh
from guard_field import paired, field
from negative_field import repair as first
from adaptive_run import panels, replay
from followup_run import assess
from event_run import field as combine
from scoring import digest
from concurrent.futures import ProcessPoolExecutor
import sys
import psutil
import numpy as np

out = base / "results"
AP_CASES = ("hidden_negative", "absent_negative")
UNCHANGED = (
    "cluster",
    "hidden_clean",
    "hidden_positive",
    "large_bias",
    "absent_positive",
    "combined",
)
BASIC = (*AP_CASES, "mixed", "shift_first", "cluster_first", *UNCHANGED)
MATRIX = (*BASIC, *("estimated_" + name for name in BASIC))


def payload(b, name, F, seed):
    t, z, a, u = (b[k] for k in ("t", "z", "a", "uid"))
    if name not in ("mixed", "shift_first", "cluster_first"):
        return replay(b, name, F)
    x, mask, alone = replay(b, "cluster", F)
    seen = np.flatnonzero((t >= 331) & (a <= 336))
    recent = seen[np.argsort(t[seen], kind="stable")[::-1]]
    last = recent[np.unique(u[recent], return_index=True)[1]]
    dist = np.full(1000, np.inf)
    dist[u[last]] = (z[last] // 32 - 15.5) ** 2 + (z[last] % 32 - 15.5) ** 2
    hit = (t >= 336) & np.isin(u, np.argsort(dist, kind="stable")[:200])
    vals = x[t, z] + b["noise"] + (b["hidden"][t, z] - x[t, z]) * hit
    check(np.array_equal(np.clip(vals, -50, 50), alone), "cluster")
    if name == "mixed":
        affected = b["affected"]
    else:
        # Earlier or later broad corruption. Keep the exact same identities.
        from airproof.rng import rng_streams

        bad = rng_streams(seed)["attacker"].choice(1000, size=200, replace=False)
        check(np.array_equal((t >= 336) & np.isin(u, bad), b["affected"]), "identities")
        affected = (t >= (330 if name == "shift_first" else 342)) & np.isin(u, bad)
    return x, mask, np.clip(vals - 12 * affected, -50, 50)


def job(args):
    seed, lock = args
    configure()
    pending = []
    for case in MATRIX:
        path = out / case / f"{seed}.json"
        if path.exists():
            j = read(path)
            check((j["case"], j["seed"], j["lock"]) == (case, seed, lock), "resume")
        else:
            pending.append((case, path))
    if not pending:
        return
    cfg, r, s, w, m, _, _, meta, b = prior.generate(seed)
    ctx = {}
    t, z, u, a = b["t"] - 48, b["z"], b["uid"], b["a"] - 48
    for case, path in pending:
        name = case.removeprefix("estimated_")
        truth, mask, val = payload(b, name, m.transition, seed)
        bg, op = b["prior"][48:], (0.612, 0.072)
        if name != case:
            src = name.startswith("hidden")
            if src not in ctx:
                ctx[src] = panels(cfg, s if src else r, w, seed)
            bg, op = ctx[src][2:4]
        q = float(np.quantile(truth[:48], 0.95))
        ap = [None, None]
        ref = None
        if case in AP_CASES:
            p, c = prior.path(seed, *case.split("_"))
            d = read(p)
            check(
                d["cache"] == sha(c)
                and d["trace"] == meta["trace"]
                and d["world"] == digest(truth)
                and d["readings"] == digest(val)
                and d["selected_hash"] == meta["selected_hash"]
                and d["lock"] == sha(prior.dest / "manifest.json")
                and d["peak"] <= 8 + 1e-9,
                "AP identity",
            )
            ref = sha(p)
            with np.load(c) as cache:
                for n, key in enumerate(("live", "reconstructed")):
                    ap[n] = cache[key]
                    check(digest(ap[n]) == d["scores"][key]["prediction"], "AP")
        result = {}
        for n, clock in enumerate(("live", "reconstructed")):
            old, new, o = paired(bg, t, z, u, a, val, n * 6, op)
            mid = old
            if o.any():
                mid = [pair for pair in old if not o[pair[0][0]]]
                mid.extend(first(bg, t, z, u, a, val, n * 6, op, o))
                mid.sort(key=lambda pair: pair[0][0])
            increments = {
                "sparse": field(old, bg),
                "profile": field(mid, bg),
                "guard": field(new, bg),
            }
            check(
                np.array_equal(increments["sparse"][o == 0], increments["guard"][o == 0]),
                "inactive identity",
            )
            scores = assess(truth, mask, bg, increments, ap[n], {})
            if ap[n] is not None:
                for inc in increments.values():
                    check(
                        np.array_equal(
                            combine(ap[n], bg, inc) >= q,
                            (ap[n] >= q) | ((inc >= 4) & (bg + inc >= q)),
                        ),
                        "field",
                    )
                raw = d["scores"][clock]
                for scope, baseline in (("grid", raw), ("local", raw["local"])):
                    check(
                        all(
                            scores["AP"][scope][k] == baseline[k]
                            for k in ("n", "sse", "events", "tp", "fp")
                        ),
                        "AP scores",
                    )
            result[clock] = dict(
                scores=scores,
                hashes={k: digest(v) for k, v in increments.items()},
                offsets=[[int(k), float(o[k])] for k in np.flatnonzero(o)],
                sparse=[d0 for d0, _ in old],
                profile=[d0 for d0, _ in mid],
                guard=[d0 for d0, _ in new],
            )
        save(
            path,
            dict(
                seed=seed,
                case=case,
                lock=lock,
                transport=meta["trace"],
                selection=meta["selected_hash"],
                world=digest(truth),
                payload=digest(val),
                background=digest(bg),
                stencil=op,
                threshold=q,
                ap=ref,
                clock=result,
            ),
        )
        print(case, seed, flush=True)


def seal():
    files = [
        p.split("/", 1)[1]
        for p in read(base.parent / "adaptive/results/manifest.json")["files"]
        if p.startswith("citizen_study/") and not p.startswith("citizen_study/restore/")
    ]
    return prior.tr.seal(
        out,
        dict(
            seeds=fresh,
            cases=list(MATRIX),
            transport=sha(base / "transport/manifest.json"),
            core=sha(base / "core/manifest.json"),
        ),
        files
        + [
            "guard_inputs.py",
            "guard_run.py",
            "guard_field.py",
            "guard_report.py",
            "negative_field.py",
            "guard/design.json",
            "guard/transport_design.json",
            "guard/seed_check.json",
        ],
    )


if __name__ == "__main__":
    token = seal()
    n = int(sys.argv[1])
    if n:
        check(0 < n <= 4 and psutil.virtual_memory().available / 2**30 > 3 + 1.05 * n, "RAM")
        with ProcessPoolExecutor(n) as pool:
            list(pool.map(job, [(seed, token) for seed in fresh]))
