"""Build local development inputs only from a previously scored cohort."""

from common import ROOT, HERE, read, check
import entrant_inputs as ctx
import station_control as stations
from event_run import scenario
from scoring import digest
import numpy as np
from concurrent.futures import ProcessPoolExecutor

DEV = [2098432800, 2098432801, 2098432803, 2098432805, 2098432807, 2098432810]
folder = ROOT / "build/adaptive_dev"


def public_inputs(cfg, refs, weather, seed):
    sensors = stations.stations(refs)
    public = ctx.prior.j.backbone(refs, weather, cfg, seed)
    op, *_, a = stations.context("estimated", None, public, sensors)
    return sensors[0], sensors[1], a[:624], np.array([op[528, 528], op[528, 529]])


def job(seed):
    check(seed in DEV, "dev seed")
    ctx.configure()
    cfg, r, s, w, m, rec, arr, meta, b = ctx.prior.generate(seed)
    d = dict(b)
    for tag, refs in (("hidden", s), ("absent", r)):
        cells, meas, a, stencil = public_inputs(cfg, refs, w, seed)
        old = read(HERE / "entrant/results" / ("estimated_" + tag) / f"{seed}.json")
        check(digest(a) == old["background"], "old background")
        d["stations_" + tag] = meas
        d["estimated_" + tag] = a
        d["cells"] = cells
        d["stencil"] = stencil
    for case in (
        "hidden_clean",
        "hidden_positive",
        "absent_positive",
        "cluster",
        "large_bias",
        "small",
        "absent_clean",
    ):
        truth, mask, vals = scenario(b, case, m.transition)
        old = read(HERE / "entrant/results" / case / f"{seed}.json")
        check(old["payload"] == digest(vals) and old["world"] == digest(truth), "dev identity")
        d["v_" + case] = vals
        if case == "small":
            d["small"] = truth
            d["small_mask"] = mask
    folder.mkdir(exist_ok=True, parents=True)
    np.savez(folder / f"{seed}.npz", **d)
    print(seed, stencil, cells, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(job, DEV))
