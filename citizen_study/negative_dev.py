from common import ROOT
from negative_field import offsets, repair, field, decide
import numpy as np
from adaptive_public import calibrate
from glob import glob
import sys

for f in sorted(glob(str(ROOT / "build/adaptive_dev/2*.npz"))):
    d = dict(np.load(f))
    t, z, u, a = [d[k] for k in ("t", "z", "uid", "a")]
    x = d["hidden"]
    val = np.clip(x[t, z] + d["noise"] - 12 * d["affected"], -50, 50)
    bg, op = d["prior"][48:], (0.612, 0.072)
    if "mixed" in sys.argv:
        x = d["nominal"]
        seen = np.flatnonzero((t >= 331) & (a <= 336))
        recent = seen[np.argsort(t[seen], kind="stable")[::-1]]
        last = recent[np.unique(u[recent], return_index=True)[1]]
        distance = np.full(1000, np.inf)
        distance[u[last]] = (z[last] // 32 - 15.5) ** 2 + (z[last] % 32 - 15.5) ** 2
        hit = (t >= 336) & np.isin(u, np.argsort(distance, kind="stable")[:200])
        val = np.clip(
            x[t, z] + d["noise"] + (d["hidden"][t, z] - x[t, z]) * hit - 12 * d["affected"], -50, 50
        )
    if "est" in sys.argv:
        bg, op, _ = calibrate(
            d["cells"],
            d["stations_absent" if "mixed" in sys.argv else "stations_hidden"],
            d["stencil"],
        )
    for lag in (0, 6):
        if lag and "live" in sys.argv:
            continue
        o = offsets(bg, t - 48, z, a - 48, val, lag)
        tr = repair(bg, t - 48, z, u, a - 48, val, lag, op, o)
        h = field(tr, bg)
        q = np.quantile(x[:48], 0.95)
        mask = d["foot"][48:]
        event = x[48:] >= q
        alarm = (bg + h >= q) & (h >= 4)
        if "details" in sys.argv:
            for v, _ in tr:
                if 288 <= v[0] < 312 and (decide(v, "sparse") == ("mixed" in sys.argv)):
                    print([round(v[q], 1) for q in (0, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 17, 18)])
        print(
            f[-8:],
            lag,
            o.nonzero()[0][:2],
            np.count_nonzero(o),
            round((event & mask & alarm).sum() / (event & mask).sum(), 3)
            if (event & mask).any()
            else None,
            (alarm & ~event).sum(),
            "".join(
                "Y"
                if decide(v, "sparse")
                else "!"
                if v[5]
                else "b"
                if v[4]
                else "c"
                if v[18]
                else "-"
                if v[17] < 25
                else "x"
                for v, h in tr
                if 288 <= v[0] < 312
            ),
            flush=True,
        )
