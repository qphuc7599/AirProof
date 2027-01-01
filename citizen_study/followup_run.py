"""Paired S2 and S15 scoring with frozen original AirProof and local ablations."""

from common import check, read, save, sha
from followup_transport import base, fresh, configure, prior
from followup_field import infer, Rules
from event_run import cases, scenario, field, score
from event_field import estimate
from corroboration import confirm
from scoring import digest
import station_control as stations
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import psutil, sys, time

out = base / "results"
design_path = base / "design.json"
EXTRA = ("small_unseen", "intermittent_unseen", "estimated_hidden", "estimated_absent")
MATRIX = (*cases, *EXTRA)
NAMES = ("sequential", "censored", "multiscale", "witness", "margin")


def unseen(b, case, F):
    origin = np.zeros_like(b["nominal"])
    space = origin.reshape(-1, 32, 32)
    if case == "small_unseen":
        space[372:396, 20:22, 14:16] = 5.0
    elif case == "intermittent_unseen":
        for start in (248, 258, 268):
            space[start : start + 6, 14:16, 21:25] = 4.0
    else:
        raise ValueError(case)
    truth = b["nominal"] + prior.j.advance(np.zeros(1024), F, origin)
    vals = np.clip(truth[b["t"], b["z"]] + b["noise"], -50, 50)
    return truth, origin > 0, vals


def assess(truth, support, background, fields, ap, flags):
    y = truth[48:]
    threshold = float(np.quantile(truth[:48], 0.95))
    pos = y >= threshold
    masks = {"local": support[48:], "grid": np.ones_like(pos)}
    results = {}
    for name, value in fields.items():
        check(
            value.shape == background.shape
            and np.isfinite(value).all()
            and value.min() >= 0
            and value.max() <= 36,
            "invalid increment",
        )
        flags[name] = (value >= 4) & (background + value >= threshold)
        if ap is not None:
            pred = field(ap, background, value)
            check(np.min(pred - ap) >= 0 and np.max(pred - ap) <= 36 + 1.0e-9, "separate output")
        else:
            pred = background + value
        results[name] = {
            area: score(pos, pred >= threshold, mask, y, pred) for area, mask in masks.items()
        }
    reference = background if ap is None else ap
    if ap is not None:
        results["AP"] = {
            area: score(pos, ap >= threshold, mask, y, ap) for area, mask in masks.items()
        }
    results["public_physics"] = {
        area: score(pos, background >= threshold, mask, y, background)
        for area, mask in masks.items()
    }
    for name, flag in flags.items():
        results[name + "_alarm"] = {area: score(pos, flag, mask) for area, mask in masks.items()}
        results[name + "_new"] = {
            area: score(pos, flag & (reference < threshold), mask) for area, mask in masks.items()
        }
    return results


def job(args):
    seed, token = args
    configure()
    plan = read(design_path)
    candidate = Rules(**plan["rules"])
    items = []
    for case in MATRIX:
        p = out / case / f"{seed}.json"
        if p.exists():
            r = read(p)
            check((r["lock"], r["case"], r["seed"]) == (token, case, seed), "resume mismatch")
        else:
            items.append((case, p))
    if not items:
        return
    cfg, refs, altrefs, weather, mech, records, arr, meta, b = prior.generate(seed)
    t, z, u, a = b["t"] - 48, b["z"], b["uid"], b["a"] - 48
    prior_field = b["prior"][48:]
    for case, p in items:
        start = time.monotonic()
        background = prior_field
        stencil = (0.612, 0.072)
        if case in ("small_unseen", "intermittent_unseen"):
            truth, mask, vals = unseen(b, case, mech.transition)
        elif case.startswith("estimated"):
            src = case.split("_")[1]
            truth, mask, vals = scenario(b, src + "_clean", mech.transition)
            r = altrefs if src == "hidden" else refs
            public = prior.j.backbone(r, weather, cfg, seed)
            operator, *_, fitted = stations.context("estimated", mech, public, stations.stations(r))
            background = fitted[:624]
            site = 16 * 32 + 16
            stencil = (float(operator[site, site]), float(operator[site, site + 1]))
        else:
            truth, mask, vals = scenario(b, case, mech.transition)
        ap = [None, None]
        old_alarm = [None, None]
        base_hash = None
        if case in cases[:6]:
            raw, cached = prior.path(seed, *case.split("_"))
            d = read(raw)
            check(
                d["cache"] == sha(cached)
                and d["trace"] == meta["trace"]
                and d["world"] == digest(truth)
                and d["readings"] == digest(vals)
                and d["selected_hash"] == meta["selected_hash"]
                and d["lock"] == sha(prior.dest / "manifest.json")
                and d["peak"] <= 8 + 1e-9,
                "AP identity",
            )
            base_hash = sha(raw)
            with np.load(cached) as cache:
                ap = [cache["live"], cache["reconstructed"]]
                for n, k in enumerate(("live", "reconstructed")):
                    check(digest(ap[n]) == d["scores"][k]["prediction"], "prediction identity")
                replay = tuple(
                    replace(o, value=float(v)) for o, v in zip(records, vals, strict=True)
                )
                old_alarm, _ = confirm(cache["public"], replay, arr)
        result = {}
        for n, clock in enumerate(("live", "reconstructed")):
            lag = 6 * n
            h, old_proposals = estimate(background, t, z, u, a, vals, lag)
            new, new_proposals = infer(
                background, t, z, u, a, vals, lag, candidate, stencil=stencil
            )
            fields = {"G": h[0], "H": h[1], **dict(zip(NAMES, new, strict=True))}
            flags = {} if old_alarm[n] is None else {"F": old_alarm[n]}
            results = assess(truth, mask, background, fields, ap[n], flags)
            if base_hash:
                ds = d["scores"][clock]
                for scope, ref in (("grid", ds), ("local", ds["local"])):
                    check(
                        all(
                            results["AP"][scope][m] == ref[m]
                            for m in ("n", "sse", "events", "tp", "fp")
                        ),
                        "AP score mismatch",
                    )
            result[clock] = dict(
                scores=results, proposals=new_proposals, baseline_proposals=len(old_proposals)
            )
        save(
            p,
            dict(
                seed=seed,
                case=case,
                lock=token,
                transport=meta["trace"],
                selection=meta["selected_hash"],
                world=digest(truth),
                payload=digest(vals),
                background=digest(background),
                ap=base_hash,
                threshold=float(np.quantile(truth[:48], 0.95)),
                clock=result,
                seconds=time.monotonic() - start,
            ),
        )
        print(seed, case, flush=True)


def seal():
    return prior.tr.seal(
        out,
        dict(
            seeds=fresh,
            cases=list(MATRIX),
            transport=sha(base / "transport/manifest.json"),
            core=sha(base / "core/manifest.json"),
        ),
        [
            "followup_run.py",
            "followup_field.py",
            "followup_inputs.py",
            "followup_transport.py",
            "followup_report.py",
            "followup_dispatch.py",
            "followup/design.json",
            "followup/seed_check.json",
            "followup/transport_design.json",
            "event_run.py",
            "event_field.py",
            "event_inputs.py",
            "event_transport.py",
            "hidden.py",
            "corroboration.py",
            "station_control.py",
        ],
    )


if __name__ == "__main__":
    token = seal()
    n = int(sys.argv[1])
    if n:
        check(psutil.virtual_memory().available / 2**30 > 3 + 1.1 * n, "worker memory")
        # Results can be generated in batches once every matched AP control
        # for the batch has arrived. Never recompute an exact locked result.
        selected_seeds = fresh if len(sys.argv) == 2 else [int(s) for s in sys.argv[2:]]
        check(bool(selected_seeds) and set(selected_seeds) <= set(fresh), "unregistered seed")
        with ProcessPoolExecutor(max_workers=n) as pool:
            list(pool.map(job, [(s, token) for s in selected_seeds]))
