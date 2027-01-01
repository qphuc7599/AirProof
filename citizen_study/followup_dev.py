"""Run a bounded development grid on previously viewed seeds."""

from common import ROOT, HERE, save
from followup_field import infer, Rules
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import sys


def dev(job):
    f, levels = job
    d = dict(np.load(f))
    b = d["prior"][48:]
    ts, z, u, a = (d[k] for k in ("t", "z", "uid", "a"))
    q = np.quantile(d["nominal"][:48], 0.95)
    rows = []
    for case in (
        "hidden_clean",
        "small",
        "cluster",
        "large_bias",
        "hidden_positive",
        "absent_positive",
        "absent_clean",
    ):
        y = (
            d["hidden"]
            if case.startswith("hidden")
            else d["x_small"]
            if case == "small"
            else d["nominal"]
        )[48:]
        sig = (d["mask_small"] if case == "small" else d["foot"])[48:]
        pos = y >= q
        for scan, cross, external, strict in levels:
            h, _ = infer(
                b,
                ts - 48,
                z,
                u,
                a - 48,
                d["v_" + case],
                0,
                Rules(scan, cross, external, strict_witnesses=strict),
                stages=(3, 4, 5),
            )
            for k in (2, 3, 4):
                p = (h[k] >= 4) & (b + h[k] >= q)
                hit = np.flatnonzero((p & pos & sig).any(1))
                delay = int(hit[0] - np.flatnonzero(sig.any(1))[0]) if hit.size else None
                rows.append(
                    dict(
                        seed=int(f.stem),
                        case=case,
                        stage=k + 1,
                        scan=scan,
                        cross=cross,
                        external=external,
                        strict=strict,
                        tp=int((p & pos).sum()),
                        fp=int((p & ~pos).sum()),
                        local_tp=int((p & pos & sig).sum()),
                        local_n=int((pos & sig).sum()),
                        delay=delay,
                    )
                )
    print(f.stem, flush=True)
    return rows


if __name__ == "__main__":
    paths = sorted((ROOT / "build/followup_dev").glob("*.npz"))
    strict = sys.argv[1] == "strict"
    levels = (
        [(9, 4, 1, True), (12, 5, 3, True)] if strict else [(10, 8, 4, False), (12, 5, 3, False)]
    )
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = sum(pool.map(dev, [(p, levels) for p in paths]), [])
    save(
        HERE
        / ("followup/development_strict.json" if strict else "followup/development_replay.json"),
        rows,
    )
