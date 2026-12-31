"""Post hoc upper reachability of the detection threshold in the active footprint."""

import joint as j
from common import read, save, check, HERE
import numpy as np
from airproof.field import synthetic_field_with_mechanism
from airproof.rng import rng_streams
from airproof.meteorology import synthetic_public_meteorology
from airproof.records import Observation
from scoring import digest


def diagnostic(seed):
    cfg = j.old._config(j.reg, "severe_clean")
    streams = rng_streams(seed)
    x, mech = synthetic_field_with_mechanism(32, 672, streams["field"], mechanism_horizon=678)
    cells = [32 * i + k for i in (0, 10, 21, 31) for k in (0, 10, 21, 31)]
    refs = tuple(
        Observation(
            -1,
            t,
            i,
            0,
            x[t, i] + streams["reference"].normal(0, 0.5),
            0.5,
            1.0,
            0,
            "",
            t,
            t,
            source_class="regulatory",
        )
        for t in range(672)
        for i in cells
    )
    F = mech.transition
    truth, newrefs, _, mask = j.patch(x, refs, {}, F, [])
    center = j.backbone(
        newrefs, synthetic_public_meteorology(672, streams["public_meteorology"]), cfg, seed
    )
    forward = np.vstack(
        [np.full(1024, 12.0), j.advance(np.full(1024, 12.0), F, mech.exogenous_forcing[1:672])]
    )
    row = read(HERE / "evidence/S2/hidden" / f"{seed}.json")
    check(
        digest(center) == row["public"]
        and digest(truth) == row["world"]
        and digest(forward[48:])
        == row["arms"]["severe_clean"]["a"]["metrics"]["live"]["prediction"],
        "hidden inputs",
    )
    threshold = np.quantile(truth[:48], 0.95)
    pos = mask & (truth >= threshold)
    out = dict(seed=seed, events=int(pos.sum()), threshold=float(threshold))
    for name, base in [("stations", center[:672]), ("forward", forward)]:
        headroom = base[pos] + 8 - threshold
        out[name] = dict(reachable=int((headroom >= 0).sum()), max_margin=float(headroom.max()))
    return out


if __name__ == "__main__":
    rows = [diagnostic(seed) for seed in j.seeds]
    save(HERE / "evidence/reachability.json", rows)
    print(
        {k: sum(r[k]["reachable"] for r in rows) for k in ["stations", "forward"]},
        sum(r["events"] for r in rows),
    )
