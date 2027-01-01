"""Rebuild local development arrays from already scored worlds."""

from common import check, ROOT, read, sha
import event_inputs as p
from event_run import scenario, cases
from scoring import digest
import numpy as np
from concurrent.futures import ProcessPoolExecutor


def job(seed):
    d = ROOT / "build/followup_dev" / f"{seed}.npz"
    if d.exists():
        return
    *_, mech, _, _, meta, b = p.generate(seed)
    x = {k: v for k, v in b.items()}
    for case in cases:
        truth, mask, vals = scenario(b, case, mech.transition)
        actual = read(p.et.base / "results" / case / f"{seed}.json")
        check(
            actual["readings"] == digest(vals) and actual["world"] == digest(truth),
            "development identity",
        )
        x["v_" + case] = vals
        if case in ("small", "wide", "rectangle"):
            x["x_" + case], x["mask_" + case] = truth, mask
    d.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(d, **x)
    print(seed, sha(d), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(job, [2087365100, 2087365101, 2087365103, 2087365105, 2087365107, 2087365110])
        )
