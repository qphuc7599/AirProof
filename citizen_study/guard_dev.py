from common import ROOT
import numpy as np
from guard_field import repair, field, offsets, decide
from glob import glob
import sys
from concurrent.futures import ProcessPoolExecutor


def run(f):
    d = dict(np.load(f))
    t, z, u, a = [d[k] for k in ("t", "z", "uid", "a")]
    for case in ("hidden_negative", "mixed"):
        x = d["hidden" if case == "hidden_negative" else "nominal"]
        bg, op = d["prior"][48:], (0.612, 0.072)
        if "est" in sys.argv:
            suffix = "_mixed" if case == "mixed" else ""
            bg, op = d["estimated" + suffix], tuple(d["op" + suffix])
        lag = 6 if "lag" in sys.argv else 0
        v = d[case]
        o = offsets(bg, t - 48, z, a - 48, v, lag)
        tr = repair(bg, t - 48, z, u, a - 48, v, lag, op, o)
        q = np.quantile(x[:48], 0.95)
        mask = d["foot"][48:]
        event = x[48:] >= q
        h = field([(r, v) for r, v, e in tr], bg)
        alarm = (bg + h >= q) & (h >= 4)
        recall = (
            float((event & mask & alarm).sum() / (event & mask).sum())
            if (event & mask).any()
            else None
        )
        print(f[-8:], case, recall, int((alarm & ~event).sum()), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, sorted(glob(str(ROOT / "build/guard_dev*.npz")))))
