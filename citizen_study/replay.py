"""Replay only the missing shared transport selection. Cache indices, not private payloads."""

from common import HERE, ROOT, H, REG, activate, check, sha, read, save, lock

activate("joint")
import run_v7_shared_resource_confirmation as old

old.ROOT = ROOT
import json, hashlib, time, sys, platform, psutil, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from airproof.records import canonical_json
from airproof.config import config_hash
from airproof.simulator import generate_world

reg = old._load_registration(REG)
seeds = reg["worlds"]["seeds"]
cache = ROOT / "build" / "selection"
out = HERE / "evidence" / "transport"


def history(seed, cell):
    p = H / "jobs" / str(seed) / cell
    h = read(p / "result.json")
    check(
        h["seed"] == seed
        and h["cell"] == cell
        and h["status"] == "complete"
        and h["source_lock_sha256"] == sha(H / "source_lock.json"),
        "history",
    )
    check(h["config_hash"] == config_hash(old._config(reg, cell)), "configuration")
    return h


def selected(world, indices, times):
    from dataclasses import replace

    rec = tuple(
        replace(world.observations[i], epoch=world.observations[i].epoch - 48) for i in indices
    )
    arrivals = {r.nullifier: int(t) - 48 for r, t in zip(rec, times, strict=True)}
    check(
        len(arrivals) == len(rec)
        and all(0 <= r.epoch < 624 and 0 <= arrivals[r.nullifier] - r.epoch <= 6 for r in rec),
        "lag or duplicate",
    )
    digest = hashlib.sha256(
        canonical_json(
            [
                dict(
                    nullifier=r.nullifier,
                    epoch=r.epoch,
                    arrival=arrivals[r.nullifier],
                    quality=r.quality,
                )
                for r in rec
            ]
        )
    ).hexdigest()
    return rec, arrivals, digest


def replay(pair):
    seed, token = pair
    start = time.monotonic()
    p = out / f"{seed}.json"
    dest = cache / f"{seed}.npz"
    if p.exists() and dest.exists():
        check(read(p)["lock"] == token and sha(dest) == read(p)["cache_sha256"], "stale selection")
        return seed
    cfg = old._config(reg, "severe_clean")
    hist = history(seed, "severe_clean")
    attack = history(seed, "severe_hotspot")
    world = generate_world(cfg, seed)
    trace, _ = old.coupled_public_trace(cfg, seed, world.observations)
    check(trace.trace_hash == hist["trace_hash"] == attack["trace_hash"], "trace")
    print(seed, "trace verified", flush=True)
    tr, col = old.integrated_transport_reviewer(
        trace,
        world.observations,
        cfg,
        policy=reg["execution"]["relay_policy"],
        fairness=True,
        allocation_policy=reg["execution"]["allocation_policy"],
    )
    for k in ["raw_generated", "raw_delivered", "raw_timely_delivered", "receipt_issued"]:
        check(tr.metrics[k] == hist["transport"][k], k)
    keep = [r for r in col.selected if 48 <= r.epoch < 672]
    pos = {r.nullifier: i for i, r in enumerate(world.observations)}
    indices = np.array([pos[r.nullifier] for r in keep], dtype="int32")
    times = np.array([col.selection_times[r.nullifier] for r in keep], dtype="int16")
    received = np.array([tr.raw_arrivals[r.nullifier] for r in keep], dtype="int16")
    check(
        all(r.epoch <= a <= t <= r.epoch + 6 for r, a, t in zip(keep, received, times)), "arrival"
    )
    rec, arr, sel = selected(world, indices, times)
    check(
        sel == hist["selected_hash"] == attack["selected_hash"]
        and len(keep) == hist["selected_count"],
        "selection",
    )
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, indices=indices, times=times, received=received)
    eligible = [r for r in world.observations if 48 <= r.epoch < 672]
    save(
        p,
        dict(
            seed=seed,
            lock=token,
            config_hash=hist["config_hash"],
            trace=trace.trace_hash,
            selected_hash=sel,
            cache_sha256=sha(dest),
            generated=len(world.observations),
            eligible=len(eligible),
            timely=sum(tr.raw_arrivals.get(r.nullifier, 9999) <= r.epoch + 6 for r in eligible),
            selected=len(keep),
            same_epoch=sum(int(t) == r.epoch for t, r in zip(times, keep)),
            delivered=len(tr.raw_arrivals),
            peak_mb=psutil.Process().memory_info().peak_wset / 2**20,
            seconds=time.monotonic() - start,
        ),
    )
    print(seed, "selection verified", round(time.monotonic() - start), flush=True)
    return seed


if __name__ == "__main__":
    files = [
        HERE / "common.py",
        HERE / "replay.py",
        H / "source_lock.json",
        *sorted((ROOT / "airproof").glob("*.py")),
        *sorted((HERE / "restore/joint").rglob("*.py")),
    ]
    token = lock(
        out,
        files,
        dict(
            seeds=seeds,
            python=platform.python_version(),
            numpy=np.__version__,
            rule="all scored selected, indices in simulator order, selection clock <= acquisition+6",
        ),
    )
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        print(list(pool.map(replay, [(s, token) for s in seeds])))
