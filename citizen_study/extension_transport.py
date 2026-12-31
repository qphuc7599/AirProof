"""One fresh joint transport pass per independent world. Keep index cache local."""

from replay import old, selected, reg, seeds
from common import HERE, ROOT, H, read, check, save, sha, lock
from airproof.config import config_hash
from airproof.rng import seed_map
import numpy as np
import sys, time, platform, scipy, psutil
from concurrent.futures import ProcessPoolExecutor

E = HERE / "extension"
plan = read(E / "design.json")
fresh = plan["fresh"]
dst = E / "transport"
cache = ROOT / "build" / "extension_selection"
check(
    len(set(fresh)) == 12
    and not set(fresh) & set(seeds)
    and [plan["smoke_seed"], *fresh] == read(E / "seed_check.json")["seeds"],
    "fresh seeds",
)


def seal(folder, extra, files):
    files = [
        HERE / k
        for k in [
            "common.py",
            "joint.py",
            "replay.py",
            "scoring.py",
            "extension_transport.py",
            *files,
        ]
    ] + [
        E / "design.json",
        E / "seed_check.json",
        H / "source_lock.json",
        *sorted((ROOT / "airproof").glob("*.py")),
        *sorted((HERE / "restore/joint").rglob("*.py")),
    ]
    return lock(
        folder,
        files,
        dict(
            **extra,
            python=platform.python_version(),
            scipy=scipy.__version__,
            numpy=np.__version__,
            parent="cb2eb3be5db3894011ddb8960b14f497138bd53a",
        ),
    )


def simulate(cfg, seed):
    w = old.generate_world(cfg, seed)
    trace, _ = old.coupled_public_trace(cfg, seed, w.observations)
    tr, col = old.integrated_transport_reviewer(
        trace,
        w.observations,
        cfg,
        policy=reg["execution"]["relay_policy"],
        fairness=True,
        allocation_policy=reg["execution"]["allocation_policy"],
    )
    m = tr.metrics
    limits = dict(
        max_contact_direction_bytes=1024,
        max_control_direction_bytes=128,
        max_raw_buffer_bytes=18432,
        max_release_buffer_bytes=6144,
        max_live_tokens=4,
        max_live_copies=4,
        token_violations=0,
        audit_capacity_rejected=0,
    )
    check(all(m[k] <= v for k, v in limits.items()), "resource failure")
    check(
        all(
            a["spent"] <= 83200 and (not a["feasible"] or a["constraint_satisfied"])
            for a in col.allocations
        ),
        "allocation",
    )
    check(m["receipt_issued"] == len(col.selected) == m["audit_terminal_issued"], "audit count")
    pos = {r.nullifier: i for i, r in enumerate(w.observations)}
    keep = [r for r in col.selected if 48 <= r.epoch < 672]
    ix = np.array([pos[r.nullifier] for r in keep], dtype=np.int32)
    times = np.array([col.selection_times[r.nullifier] for r in keep], dtype=np.int16)
    received = np.array([tr.raw_arrivals[r.nullifier] for r in keep], dtype=np.int16)
    check(
        all(
            r.epoch <= a <= t <= r.epoch + 6 for r, a, t in zip(keep, received, times, strict=True)
        ),
        "clock",
    )
    _, _, sel = selected(w, ix, times)
    eligible = [r for r in w.observations if r.epoch >= 48]
    summary = dict(
        seed=seed,
        trace=trace.trace_hash,
        selected_hash=sel,
        config=config_hash(cfg),
        streams=seed_map(seed),
        eligible=len(eligible),
        timely=sum(tr.raw_arrivals.get(r.nullifier, 9999) <= r.epoch + 6 for r in eligible),
        used=len(keep),
        same_epoch=sum(int(t) == r.epoch for t, r in zip(times, keep)),
        peak_spent=max(a["spent"] for a in col.allocations),
        metrics={
            k: m[k]
            for k in [
                *limits,
                "raw_generated",
                "raw_delivered",
                "receipt_issued",
                "audit_terminal_issued",
                "total_wire_bytes",
            ]
        },
    )
    return summary, dict(indices=ix, times=times, received=received)


def job(spec):
    seed, token = spec
    start = time.monotonic()
    path = dst / f"{seed}.json"
    obj = cache / f"{seed}.npz"
    if path.exists() and obj.exists():
        check(read(path)["lock"] == token and sha(obj) == read(path)["cache_sha256"], "stale cache")
        return
    cfg = old._config(reg, "severe_clean")
    info, arrays = simulate(cfg, seed)
    cache.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(obj, **arrays)
    save(
        path,
        dict(
            **info,
            lock=token,
            cache_sha256=sha(obj),
            seconds=time.monotonic() - start,
            peak_MB=psutil.Process().memory_info().peak_wset / 2**20,
        ),
    )
    print(seed, "verified", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        from airproof.config import with_overrides

        cfg = with_overrides(
            old._config(reg, "severe_clean"),
            {"world.agents": 32, "world.steps": 64, "attack.start_epoch": 50},
        )
        print(simulate(cfg, plan["smoke_seed"])[0]["used"])
    else:
        token = seal(dst, dict(seeds=fresh), [])
        if sys.argv[1] != "lock":
            with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
                list(pool.map(job, [(s, token) for s in fresh]))
