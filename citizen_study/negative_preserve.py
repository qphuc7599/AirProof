"""Verify prior nonnegative cases at the routing boundary. No prior solver reruns."""

from common import ROOT, check, read, save, sha
from adaptive_run import MATRIX, ESTIMATED, panels, replay, prior, base, configure, fresh
from negative_inputs import base as target
from negative_field import offsets
from scoring import digest
from dataclasses import replace
import numpy as np


def job(seed):
    configure()
    cfg, r, s, w, m, _, _, meta, b = prior.generate(seed)
    contexts = {}
    rows = []
    for case in MATRIX:
        if case.endswith("negative"):
            continue
        path = base / "results" / case / f"{seed}.json"
        saved = read(path)
        est = case.startswith("estimated_")
        name = ESTIMATED[case[10:]] if est else case
        x, mask, val = replay(b, name, m.transition)
        bg = b["prior"][48:]
        if est:
            tag = (
                "hidden"
                if name.startswith("hidden")
                else ("small" if name == "small" else "absent")
            )
            if tag not in contexts:
                sensors = s if tag == "hidden" else r
                if tag == "small":
                    delta = x - b["nominal"]
                    sensors = tuple(
                        replace(o, value=float(o.value + delta[o.epoch, o.cell])) for o in r
                    )
                contexts[tag] = panels(cfg, sensors, w, seed)[2]
            bg = contexts[tag]
        check(
            (
                saved["selection"],
                saved["transport"],
                saved["world"],
                saved["payload"],
                saved["background"],
            )
            == (meta["selected_hash"], meta["trace"], digest(x), digest(val), digest(bg)),
            "archived inputs",
        )
        for clock, lag in (("live", 0), ("reconstructed", 6)):
            shift = offsets(bg, b["t"] - 48, b["z"], b["a"] - 48, val, lag)
            rows.append(
                dict(
                    case=case,
                    seed=seed,
                    clock=clock,
                    changed_route=np.flatnonzero(shift).tolist(),
                    original=sha(path),
                    field=saved["clock"][clock]["hashes"]["sparse"],
                )
            )
    return rows


if __name__ == "__main__":
    for p, h in read(base / "checksums.json").items():
        check(sha(ROOT / p) == h, p)
    for p, h in read(base / "results/manifest.json")["files"].items():
        check(sha(ROOT / p) == h, p)
    rows = [entry for seed in fresh for entry in job(seed)]
    save(
        target / "preservation.json",
        dict(detector=sha(target.parent / "negative_field.py"), cases=rows),
    )
    print(len(rows), sum(bool(r["changed_route"]) for r in rows))
