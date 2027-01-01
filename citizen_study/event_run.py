"""Matched event replay. Only score() and scenario creation read any labels."""

from common import check, read, save, sha
import event_inputs as inp
from event_inputs import et, tr
from event_field import estimate
import numpy as np
from scoring import digest
from corroboration import confirm
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import sys, time, psutil

base = et.base
out = base / "results"
cases = (
    "hidden_clean",
    "hidden_positive",
    "hidden_negative",
    "absent_clean",
    "absent_positive",
    "absent_negative",
    "small",
    "wide",
    "rectangle",
    "mimic",
    "cluster",
    "large_bias",
)
extras = {
    "small": (5, 14, 3, 3, 210, 18, 5.0),
    "wide": (23, 13, 5, 5, 452, 30, 3.0),
    "rectangle": (14, 23, 3, 6, 401, 22, 4.0),
}


def scenario(b, name, F):
    t, z, a, u = (b[k] for k in ("t", "z", "a", "uid"))
    x, mask = b["nominal"], b["foot"]
    effect = np.zeros(len(z))
    if name in cases[:6]:
        src, mode = name.split("_")
        if src == "hidden":
            x = b["hidden"]
        effect = inp.h.modes[mode] * b["affected"]
    elif name in extras:
        i, k, width, height, onset, length, amp = extras[name]
        force = np.zeros_like(x)
        force.reshape(-1, 32, 32)[onset : onset + length, i : i + width, k : k + height] = amp
        mask = force > 0
        x = x + inp.j.advance(np.zeros(1024), F, force)
    elif name in ("mimic", "cluster"):
        bad = b["affected"]
        if name == "cluster":
            seen = np.flatnonzero((t >= 331) & (a <= 336))
            recent = seen[np.argsort(t[seen], kind="stable")[::-1]]
            latest = recent[np.unique(u[recent], return_index=True)[1]]
            distance = np.full(1000, np.inf)
            distance[u[latest]] = (z[latest] // 32 - 15.5) ** 2 + (z[latest] % 32 - 15.5) ** 2
            bad = (t >= 336) & np.isin(u, np.argsort(distance, kind="stable")[:200])
        effect = (b["hidden"][t, z] - x[t, z]) * bad
    elif name == "large_bias":
        effect = 20.0 * b["affected"]
    else:
        raise ValueError(name)
    return x, mask, np.clip(x[t, z] + b["noise"] + effect, -50, 50)


def field(ap, background, h):
    step = np.where(h >= 4, np.clip(background + h - ap, 0, 36), 0.0)
    return ap + step


def score(pos, flag, mask, y=None, pred=None):
    tp = int(np.sum(flag & pos & mask))
    fp = int(np.sum(flag & ~pos & mask))
    n = int(mask.sum())
    events = int(np.sum(mask & pos))
    hits = np.flatnonzero((flag & pos & mask).any(1))
    start = np.flatnonzero(mask.any(1))[0]
    first = np.flatnonzero((pos & mask).any(1))
    return dict(
        n=n,
        events=events,
        tp=tp,
        fp=fp,
        sse=None if pred is None else float(np.square(pred[mask] - y[mask]).sum()),
        first=int(hits[0] - start) if hits.size else None,
        since_event=int(hits[0] - first[0]) if hits.size else None,
        hours=int((flag & mask).any(1).sum()),
    )


def evaluate(x, mask, background, h_pair, ap, old):
    q = float(np.quantile(x[:48], 0.95))
    y = x[48:]
    pos = y >= q
    masks = {"grid": np.ones_like(pos), "local": mask[48:]}
    results = {}

    def add(label, pred=None, flag=None):
        if pred is not None:
            check(pred.shape == y.shape and np.isfinite(pred).all(), "invalid field")
            flag = pred >= q
        results[label] = {k: score(pos, flag, m, y, pred) for k, m in masks.items()}
        results[label]["digest"] = digest(pred if pred is not None else flag)

    add("prior", background)
    if ap is not None:
        add("AP", ap)
        add("F_alarm", flag=old)
        add("F_union", flag=old | (ap >= q))
        add("F_new", flag=old & (ap < q))
    for name, h in zip(("G", "H"), h_pair, strict=True):
        check(0 <= h.min() and h.max() <= 36, "source cap")
        add(name + "_physics", background + h)
        alarm = (h >= 4) & (background + h >= q)
        add(name + "_alarm", flag=alarm)
        if ap is not None:
            new = field(ap, background, h)
            check((new >= ap).all() and (new <= ap + 36 + 1e-10).all(), "output envelope")
            check(np.array_equal(new >= q, alarm | (ap >= q)), "threshold mismatch")
            add(name, new)
            add(name + "_new", flag=(new >= q) & (ap < q))
    return results


def worker(job):
    seed, token = job
    todo = []
    for name in cases:
        path = out / name / f"{seed}.json"
        if path.exists():
            row = read(path)
            check((row["lock"], row["seed"], row["case"]) == (token, seed, name), "resume")
        else:
            todo.append(name)
    if not todo:
        return
    cfg, r, s, w, m, rec, arr, meta, b = inp.generate(seed)
    prior = b["prior"][48:]
    t, z, u, a = b["t"] - 48, b["z"], b["uid"], b["a"] - 48
    for name in todo:
        tick = time.monotonic()
        x, mask, vals = scenario(b, name, m.transition)
        core = None
        aps = [None, None]
        alarms = [None, None]
        if name in cases[:6]:
            p, q = inp.path(seed, *name.split("_"))
            d = read(p)
            check(
                d["lock"] == sha(inp.dest / "manifest.json")
                and d["cache"] == sha(q)
                and (d["source"], d["mode"], d["seed"]) == (*name.split("_"), seed)
                and d["world"] == digest(x)
                and d["readings"] == digest(vals)
                and d["selected_hash"] == meta["selected_hash"]
                and d["trace"] == meta["trace"],
                "mismatch",
            )
            core = sha(p)
            with np.load(q) as data:
                aps = [data["live"], data["reconstructed"]]
                public = data["public"]
            items = tuple(replace(o, value=float(v)) for o, v in zip(rec, vals, strict=True))
            alarms, _ = confirm(public, items, arr)
        clocks = {}
        for idx, clock in enumerate(("live", "reconstructed")):
            hs, log = estimate(prior, t, z, u, a, vals, 6 * idx)
            metrics = evaluate(x, mask, prior, hs, aps[idx], alarms[idx])
            if core:
                old = d["scores"][clock]
                check(metrics["AP"]["digest"] == old["prediction"], "AP digest")
                for region, ref in [("grid", old), ("local", old["local"])]:
                    check(
                        all(
                            metrics["AP"][region][k] == ref[k]
                            for k in ("tp", "fp", "events", "n", "sse")
                        ),
                        "historical score",
                    )
            clocks[clock] = dict(metrics=metrics, fit=log)
        save(
            out / name / f"{seed}.json",
            dict(
                lock=token,
                seed=seed,
                case=name,
                core=core,
                trace=meta["trace"],
                selection=meta["selected_hash"],
                world=digest(x),
                readings=digest(vals),
                threshold=float(np.quantile(x[:48], 0.95)),
                background=digest(prior),
                clocks=clocks,
                seconds=time.monotonic() - tick,
            ),
        )
        print(seed, name, "saved", flush=True)


def lock():
    return tr.seal(
        out,
        dict(
            seeds=et.fresh,
            cases=list(cases),
            core=sha(inp.dest / "manifest.json"),
            transport=sha(et.folder / "manifest.json"),
        ),
        [
            "event_run.py",
            "event_inputs.py",
            "event_transport.py",
            "event_field.py",
            "event_report.py",
            "hidden.py",
            "monitor.py",
            "corroboration.py",
            "event/design.json",
            "event/transport_design.json",
            "event/seed_check.json",
        ],
    )


if __name__ == "__main__":
    token = lock()
    workers = int(sys.argv[1])
    if workers:
        check(psutil.virtual_memory().available / 2**30 > 3 + 1.05 * workers, "memory")
        check(all(inp.path(s, "absent", "positive")[0].exists() for s in et.fresh), "missing core")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker, [(s, token) for s in et.fresh]))
