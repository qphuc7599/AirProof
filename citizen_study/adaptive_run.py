"""Paired S2 and S15 scoring with frozen original AirProof and local ablations."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor


from common import check, read, save, sha

import numpy as np
import psutil
import station_control as stations

from entrant_field import infer as previous
from adaptive_field import infer, decide
from adaptive_public import calibrate
from adaptive_inputs import base, configure, fresh, prior
from event_field import estimate
from event_run import cases, scenario
from followup_field import Rules
from followup_run import assess, unseen
from scoring import digest

out = base / "results"
design_path = base / "design.json"

MATRIX = (
    *cases[:6],
    "small",
    "cluster",
    "large_bias",
    "small_unseen",
    "intermittent_unseen",
    "estimated_hidden",
    "estimated_absent",
    "estimated_cluster",
    "estimated_positive",
    "estimated_small",
    "combined",
    "estimated_combined",
)
MODES = ("early", "plain", "adaptive", "sparse")
ESTIMATED = {
    "hidden": "hidden_clean",
    "absent": "absent_clean",
    "positive": "hidden_positive",
    "cluster": "cluster",
    "small": "small",
    "combined": "combined",
}


def replay(b, name, F):
    if name in ("small_unseen", "intermittent_unseen"):
        return unseen(b, name, F)
    if name == "combined":
        # Same localized and broad interventions, added before saturation.
        x, mask, _ = scenario(b, "cluster", F)
        t, z, a, u = (b[k] for k in ("t", "z", "a", "uid"))
        seen = np.flatnonzero((t >= 331) & (a <= 336))
        recent = seen[np.argsort(t[seen], kind="stable")[::-1]]
        last = recent[np.unique(u[recent], return_index=True)[1]]
        dist = np.full(1000, np.inf)
        dist[u[last]] = (z[last] // 32 - 15.5) ** 2 + (z[last] % 32 - 15.5) ** 2
        hit = (t >= 336) & np.isin(u, np.argsort(dist, kind="stable")[:200])
        localized = (b["hidden"][t, z] - x[t, z]) * hit
        return x, mask, np.clip(x[t, z] + b["noise"] + localized + 12 * b["affected"], -50, 50)
    return scenario(b, name, F)


def panels(cfg, r, w, seed):
    sensor = stations.stations(r)
    public = prior.j.backbone(r, w, cfg, seed)
    operator, *_, fitted = stations.context("estimated", None, public, sensor)
    stencil = (float(operator[528, 528]), float(operator[528, 529]))
    updated, op, params = calibrate(*sensor, stencil)
    return fitted[:624], stencil, updated, op, params


def predictions(traces, bg):
    fields = {name: np.zeros_like(bg) for name in MODES}
    for row, step in traces:
        for name in MODES:
            if decide(row, name):
                fields[name][row[0]] = step
    check(
        np.all(fields["adaptive"] <= fields["sparse"])
        and np.all(fields["sparse"] <= fields["early"]),
        "confirmation logic",
    )
    return fields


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
    contexts = {}
    for case, p in items:
        start = time.monotonic()
        background = prior_field
        stencil = (0.612, 0.072)

        estimated = case.startswith("estimated_")
        name = ESTIMATED[case[10:]] if estimated else case
        truth, mask, vals = replay(b, name, mech.transition)
        prior_bg = background
        prior_op = stencil
        if estimated:
            tag = (
                "hidden" if name.startswith("hidden") else "small" if name == "small" else "absent"
            )
            if tag not in contexts:
                r = altrefs if tag == "hidden" else refs
                if tag == "small":
                    from dataclasses import replace

                    # Regulatory sensors see the dispersed event at their own cells.
                    delta = truth - b["nominal"]
                    r = tuple(replace(o, value=float(o.value + delta[o.epoch, o.cell])) for o in r)
                contexts[tag] = panels(cfg, r, weather, seed)
            prior_bg, prior_op, background, stencil, params = contexts[tag]
        ap = [None, None]
        f_alarm = None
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

                if case == "absent_positive":
                    from corroboration import confirm
                    from dataclasses import replace

                    replayed = tuple(
                        replace(o, value=float(v)) for o, v in zip(records, vals, strict=True)
                    )
                    f_alarm, _ = confirm(cache["public"], replayed, arr)
        result = {}
        for n, clock in enumerate(("live", "reconstructed")):
            lag = 6 * n
            old_models = {}
            if not estimated:
                if name in (
                    "hidden_clean",
                    "cluster",
                    "small",
                    "large_bias",
                    "hidden_positive",
                    "absent_positive",
                ):
                    h, _ = estimate(background, t, z, u, a, vals, lag)
                    old_models["H"] = h[1]
            # Compare exact previous margin logic on the matched data in
            # all primary comparisons. Keep original and new backgrounds separate.
            if case in (
                "estimated_hidden",
                "estimated_absent",
                "hidden_clean",
                "cluster",
                "small",
                "large_bias",
                "hidden_positive",
                "absent_positive",
            ):
                old, _ = previous(prior_bg, t, z, u, a, vals, lag, candidate, stencil=prior_op)
                old_models["previous"] = old[4]
            if case == "estimated_hidden":
                calibrated, _ = previous(
                    background, t, z, u, a, vals, lag, candidate, stencil=stencil
                )
            traces = infer(background, t, z, u, a, vals, lag, stencil)
            fields = predictions(traces, background)
            if case == "estimated_hidden":
                fields["recalibrated"] = calibrated[4]
            results = assess(
                truth, mask, background, fields, ap[n], {} if f_alarm is None else {"F": f_alarm[n]}
            )
            if estimated:
                old_scores = assess(truth, mask, prior_bg, old_models, None, {})
                old_scores["previous_public"] = old_scores.pop("public_physics")
                results.update(old_scores)
            elif old_models:
                old_scores = assess(truth, mask, background, old_models, ap[n], {})
                results.update(old_scores)
            if ap[n] is not None:
                from event_run import field

                q = np.quantile(truth[:48], 0.95)
                for inc in fields.values():
                    alert = (inc >= 4) & (background + inc >= q)
                    check(
                        np.array_equal(field(ap[n], background, inc) >= q, (ap[n] >= q) | alert),
                        "combined field trigger mismatch",
                    )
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

            result[clock] = {
                "scores": results,
                "proposals": [row for row, _ in traces],
                "hashes": {m: digest(x) for m, x in fields.items()},
            }
        save(
            p,
            {
                "seed": seed,
                "case": case,
                "lock": token,
                "transport": meta["trace"],
                "selection": meta["selected_hash"],
                "world": digest(truth),
                "payload": digest(vals),
                "background": digest(background),
                "previous_background": digest(prior_bg),
                "estimated": estimated,
                "stencil": stencil,
                "previous_stencil": prior_op,
                "station_fit": digest(params) if estimated else None,
                "ap": base_hash,
                "threshold": float(np.quantile(truth[:48], 0.95)),
                "clock": result,
                "seconds": time.monotonic() - start,
            },
        )
        print(seed, case, flush=True)


def seal():
    return prior.tr.seal(
        out,
        {
            "seeds": fresh,
            "cases": list(MATRIX),
            "transport": sha(base / "transport/manifest.json"),
            "core": sha(base / "core/manifest.json"),
        },
        [
            "adaptive_field.py",
            "adaptive_inputs.py",
            "adaptive_run.py",
            "adaptive_public.py",
            "adaptive_report.py",
            "adaptive_dispatch.py",
            "adaptive/design.json",
            "adaptive/transport_design.json",
            "adaptive/seed_check.json",
            "entrant_field.py",
            "entrant_inputs.py",
            "entrant_report.py",
            "event_report.py",
            "followup_audit.py",
            "monitor.py",
            "followup_run.py",
            "followup_field.py",
            "followup_inputs.py",
            "followup_transport.py",
            "followup_report.py",
            "followup_dispatch.py",
            "entrant/design.json",
            "entrant/seed_check.json",
            "entrant/transport_design.json",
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
        check(
            len(selected_seeds) == len(set(selected_seeds))
            and bool(selected_seeds)
            and set(selected_seeds) <= set(fresh),
            "unregistered seed",
        )
        with ProcessPoolExecutor(max_workers=n) as pool:
            list(pool.map(job, [(s, token) for s in selected_seeds]))
