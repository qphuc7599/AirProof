"""Fresh paired hidden-source test. Interventions affect readings before clipping."""

from extension_transport import E, fresh, dst, cache, seal
from common import read, check, sha, save
import joint as j
from scoring import digest, evaluate
from monitor import monitor
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from airproof.config import config_hash
from airproof.rng import rng_streams
from airproof.simulator import generate_world
from airproof.records import Observation
import sys, time

folder = E / "hidden"
modes = {"clean": 0, "negative": -12, "positive": 12}


def prepare(seed):
    p = cache / f"{seed}.npz"
    h = read(dst / f"{seed}.json")
    cfg = j.old._config(j.reg, "severe_clean")
    check(
        h["lock"] == sha(dst / "manifest.json")
        and h["seed"] == seed
        and h["cache_sha256"] == sha(p)
        and h["config"] == config_hash(cfg),
        "transport input",
    )
    w = generate_world(cfg, seed)
    with np.load(p, allow_pickle=False) as data:
        ix = data["indices"]
        records, arr, sel = j.selected(w, ix, data["times"])
    check(sel == h["selected_hash"] and len(records) == h["used"], "selected replay")
    streams = rng_streams(seed)
    noise = streams["measurement"].normal(0.0, 2.0, len(w.observations))[ix]
    bad = set(streams["attacker"].choice(1000, size=200, replace=False))
    affected = np.array([r.user_id in bad and r.epoch + 48 >= 336 for r in records])
    raw = np.array([w.truth[r.epoch + 48, r.cell] for r in records]) + noise
    check(np.array_equal(np.clip(raw, -50, 50), [r.value for r in records]), "sensor coupling")
    return (
        cfg,
        w.truth,
        w.reference_observations,
        w.public_meteorology,
        w.physical_mechanism,
        records,
        arr,
        noise,
        affected,
        h,
    )


def confusion(pos, flag, mask):
    n = int(mask.sum())
    positives = int((pos & mask).sum())
    tp = int((flag & pos & mask).sum())
    fp = int((flag & ~pos & mask).sum())
    return dict(
        n=n,
        events=positives,
        tp=tp,
        fp=fp,
        recall=tp / positives if positives else None,
        fpr=fp / (n - positives) if n > positives else None,
        precision=tp / (tp + fp) if tp + fp else None,
        flagged_hours=int((flag & mask).any(axis=1).sum()),
    )


def assess(truth, public, pair, flags, support, foot):
    check(
        truth.shape == (672, 1024)
        and flags.shape == support.shape == (2, 624, 1024)
        and foot.shape == truth.shape,
        "clock",
    )
    threshold = float(np.quantile(truth[:48], 0.95))
    pos = truth[48:] >= threshold
    active = foot[48:]
    result = {}
    for i, name in enumerate(["live", "reconstructed"]):
        primary = pair[i][:624] >= threshold
        output = {
            "twin": primary,
            "alarm": flags[i],
            "union": primary | flags[i],
            "support": support[i],
            "reachable": public[48:672] + 8 >= threshold,
        }
        result[name] = {}
        for k, f in output.items():
            hits = np.where((active & pos & f).any(axis=1))[0]
            supported = active & support[i]
            result[name][k] = dict(
                footprint=confusion(pos, f, active),
                global_grid=confusion(pos, f, np.ones_like(pos)),
                supported=confusion(pos, f, supported),
                first_hit=int(hits[0] + 48) if hits.size else None,
                flag_digest=digest(f),
            )
    return result


def one(args):
    seed, token = args
    files = [folder / src / mode / f"{seed}.json" for src in ["hidden", "absent"] for mode in modes]
    todo = []
    for p in files:
        if p.exists():
            r = read(p)
            check(
                r["seed"] == seed
                and r["lock"] == token
                and r["source"] == p.parent.parent.name
                and r["mode"] == p.parent.name,
                "resume",
            )
        else:
            todo.append(p)
    if not todo:
        return
    cfg, truth, refs, weather, mech, records, arr, noise, affected, h = prepare(seed)
    F = mech.transition
    altered, stations, _, foot = j.patch(truth, refs, {}, F, [])
    for src, x, r in [("hidden", altered, stations), ("absent", truth, refs)]:
        if not any(p.parent.parent.name == src for p in todo):
            continue
        public = j.backbone(r, weather, cfg, seed)
        raw = np.array([x[o.epoch + 48, o.cell] for o in records]) + noise
        for mode, shift in modes.items():
            path = folder / src / mode / f"{seed}.json"
            if path not in todo:
                continue
            start = time.monotonic()
            vals = np.clip(raw + shift * affected, -50, 50)
            items = tuple(replace(o, value=float(v)) for o, v in zip(records, vals, strict=True))
            flags, support = monitor(public[48:672], items, arr)
            pair, diag = j.solve(
                public[48:], public[47], F, mech.exogenous_forcing[48:678], items, arr
            )
            peak = max(float(abs(y - public[48:]).max()) for y in pair)
            check(
                peak <= 8 + 1e-9 and all(y.min() >= 0 for y in pair) and len(items) == diag["used"],
                "envelope",
            )
            details = assess(x, public, pair, flags, support, foot)
            save(
                path,
                dict(
                    seed=seed,
                    lock=token,
                    source=src,
                    mode=mode,
                    world=digest(x),
                    reference=digest(public),
                    readings=digest(vals),
                    selected_hash=h["selected_hash"],
                    trace=h["trace"],
                    affected=int(affected.sum()),
                    peak=peak,
                    diagnostics=diag,
                    scores=evaluate(x, pair, foot),
                    detections=details,
                    seconds=time.monotonic() - start,
                ),
            )
            print(seed, src, mode, "complete", flush=True)


if __name__ == "__main__":
    token = seal(
        folder,
        dict(seeds=fresh, transport=sha(dst / "manifest.json")),
        ["monitor.py", "hidden.py", "hidden_analysis.py"],
    )
    if sys.argv[1] != "lock":
        with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
            list(pool.map(one, [(s, token) for s in fresh]))
