from common import ROOT
from negative_inputs import configure, prior, fresh
from negative_run import payload
import numpy as np

configure()
for seed in fresh:
    cfg, r, s, w, m, _, _, meta, b = prior.generate(seed)
    small = {
        k: b[k]
        for k in ("uid", "a", "z", "t", "foot", "prior", "nominal", "hidden", "noise", "affected")
    }
    for name in ("mixed", "hidden_negative"):
        small[name] = payload(b, name, m.transition)[2]
    from adaptive_run import panels

    small["estimated"], small["op"] = panels(cfg, s, w, seed)[2:4]
    small["estimated_mixed"], small["op_mixed"] = panels(cfg, r, w, seed)[2:4]
    np.savez(ROOT / "build" / f"guard_dev{seed}.npz", **small)
