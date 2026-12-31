"""Station-innovation physics control and the missing positive forcing biases."""

from extension_transport import E, seal
from common import HERE, read, check, save, sha, ROOT
from scoring import evaluate, digest
import joint as j
import numpy as np
from airproof.reference import _reference_weights
from concurrent.futures import ProcessPoolExecutor
import sys, time

dst = E / "physics"
positive = dict(plus010=1.1, plus025=1.25, plus050=1.5)
cases = {**j.protocol["S1"], **j.protocol["S2"], **positive}
archive = HERE / "evidence"


def stations(refs):
    values = np.full((672, 1024), np.nan)
    for r in refs:
        check(
            r.source_class == "regulatory"
            and r.direct_arrival == r.epoch
            and np.isnan(values[r.epoch, r.cell]),
            "station provenance",
        )
        values[r.epoch, r.cell] = r.value
    cells = np.where(np.isfinite(values[0]))[0]
    check(
        len(cells) == 16
        and np.isfinite(values[:, cells]).all()
        and np.isfinite(values).sum() == 16 * 672,
        "incomplete stations",
    )
    return cells, values[:, cells]


def update(F, u, initial, start, sensors):
    cells, measurements = sensors
    weights = _reference_weights(32, tuple(map(int, cells)), 0.001, "gaussian", 2.0)
    prev = initial.copy()
    history = []
    for i, forcing in enumerate(u):
        t = start + i
        forecast = F @ prev + forcing
        if t < 672:
            forecast = forecast + 0.25 * (weights @ (measurements[t] - forecast[cells]))
        prev = np.maximum(forecast, 0.0)
        history.append(prev)
    return np.array(history)


def context(cond, mech, public, sensors):
    if cond == "estimated":
        F, u, fit = j.fitted(public[:48])
        prev = public[47]
        a = j.advance(prev, F, u)
        e = update(F, u, prev, 48, sensors)
        return F, u, prev, a, prev, e
    F = mech.transition
    U = mech.exogenous_forcing
    factor = cases[cond]
    if factor != 1:
        U = 1.2 + factor * (U - 1.2)
    init = np.full(1024, 12.0)
    a = j.advance(init, F, U[1:678])
    e = update(F, U[1:678], init, 1, sensors)
    return F, U[48:678], a[46], a[47:], e[46], e[47:]


def job(spec):
    seed, token = spec
    todo = []
    for cond in cases:
        p = dst / cond / f"{seed}.json"
        if p.exists():
            r = read(p)
            check((r["seed"], r["lock"], r["condition"]) == (seed, token, cond), "resume")
        else:
            todo.append((cond, p))
    if not todo:
        return
    x0, refs0, weather, mech, rec0, arr, meta, cfg, noise = j.records_for(seed)
    original = j.backbone(refs0, weather, cfg, seed)
    for cond, p in todo:
        tick = time.monotonic()
        x, refs, rec, public, mask = x0, refs0, rec0, original, None
        if cond == "hidden":
            x, refs, rec, mask = j.patch(x0, refs0, rec0, mech.transition, noise)
            public = j.backbone(refs, weather, cfg, seed)
        F, u, a0, a, e0, e = context(cond, mech, public, stations(refs))
        check(a.shape == e.shape == (630, 1024), "wrong horizon")
        world = digest(x)
        raw = {cell: digest(np.array([r.value for r in rs])) for cell, rs in rec.items()}
        if cond not in positive:
            past = archive / ("S1" if cond == "oracle" else "S2") / cond / f"{seed}.json"
            old = read(past)
            check(
                sha(past)
                == read(past.parent.parent / "checksums.json")[past.relative_to(ROOT).as_posix()],
                "old results",
            )
            check(
                old["world"] == world
                and old["public"] == digest(public)
                and old["forcing"] == digest(u)
                and old["transition"] == digest(F.data),
                "old context",
            )
            check(
                meta["selected_hash"] == old["transport"]["selected_hash"]
                and all(old["info"][k]["readings"] == v for k, v in raw.items()),
                "stream",
            )
            check(
                digest(a[:624])
                == old["arms"]["severe_clean"]["a"]["metrics"]["live"]["prediction"],
                "clock",
            )

        def solve(m, previous, rs=(), forward=False):
            pair, diag = j.solve(m, previous, F, u, rs, arr if rs else {}, forward)
            peak = max(float(abs(y - m).max()) for y in pair)
            check(peak <= 8 + 1e-9 and all(y.min() >= 0 for y in pair), "cap")
            return dict(metrics=evaluate(x, pair, mask), **diag, peak=peak)

        arms = dict(
            e=dict(metrics=evaluate(x, (e, e), mask), used=0, failure_rate=0.0),
            f=solve(e, e0),
            g=solve(e, e0, rec["severe_clean"]),
        )
        if cond in positive:
            arms.update(
                a=dict(metrics=evaluate(x, (a, a), mask), used=0, failure_rate=0.0),
                b=solve(public[48:], public[47]),
            )
            for cell, rs in rec.items():
                suffix = "" if cell == "severe_clean" else "_negative"
                arms["c" + suffix] = solve(public[48:], public[47], rs)
                arms["d" + suffix] = solve(a, a0, rs, True)
        save(
            p,
            dict(
                arms=arms,
                seed=seed,
                lock=token,
                world=world,
                condition=cond,
                public=digest(public),
                reference=digest(e),
                forcing=digest(u),
                transition=digest(F.data),
                selected_hash=meta["selected_hash"],
                trace=meta["trace"],
                readings=raw,
                reused=None if cond in positive else sha(past),
                seconds=time.monotonic() - tick,
            ),
        )
        print(seed, cond, "complete", flush=True)


if __name__ == "__main__":
    token = seal(
        dst,
        dict(
            seeds=j.seeds,
            cases=cases,
            historical={s: sha(archive / s / "checksums.json") for s in ("S1", "S2")},
        ),
        ["station_control.py"],
    )
    if sys.argv[1] != "lock":
        with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
            list(pool.map(job, [(s, token) for s in j.seeds]))
