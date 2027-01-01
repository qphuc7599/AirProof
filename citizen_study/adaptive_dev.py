"""Short development replay on already scored synthetic worlds only."""

from common import HERE, check, save
import importlib
from adaptive_devdata import DEV, folder
from adaptive_public import calibrate
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys


def test(seed):
    version = sys.argv[1]
    check(version in ("weighted", "pilot", "dual", "refined", "local"), "development version")
    impl = importlib.import_module(
        "adaptive_field" if version == "weighted" else "adaptive_" + version
    )
    infer, decide = impl.infer, impl.decide
    d = dict(np.load(folder / f"{seed}.npz"))
    rows = []
    q = np.quantile(d["nominal"][:48], 0.95)
    t, z, u, a = d["t"] - 48, d["z"], d["uid"], d["a"] - 48
    for cond in (
        "estimated_hidden",
        "estimated_absent",
        "hidden_clean",
        "small",
        "cluster",
        "hidden_positive",
        "absent_positive",
        "large_bias",
    ):
        case = cond if not cond.startswith("estimated") else cond[10:] + "_clean"
        source = case.startswith("hidden")
        truth = d["hidden" if source else "small" if case == "small" else "nominal"][48:]
        mask = d["small_mask" if case == "small" else "foot"][48:]
        bg = d["prior"][48:]
        op = (0.612, 0.072)
        if cond.startswith("estimated"):
            bg, op, _ = calibrate(d["cells"], d["stations_" + cond[10:]], d["stencil"])
        tr = infer(bg, t, z, u, a, d["v_" + case], 0, op)
        for mode in ("early", "plain", "strict", "adaptive", "sparse"):
            flag = np.zeros_like(mask)
            for row, step in tr:
                if decide(row, mode):
                    now = row[0]
                    flag[now] = (step >= 4) & (bg[now] + step >= q)
            pos = truth >= q
            hits = np.flatnonzero((flag & pos & mask).any(1))
            rows.append(
                dict(
                    seed=seed,
                    case=cond,
                    mode=mode,
                    local_tp=int((flag & pos & mask).sum()),
                    events=int((pos & mask).sum()),
                    fp=int((flag & ~pos).sum()),
                    tp=int((flag & pos).sum()),
                    delay=int(hits[0] - np.flatnonzero(mask.any(1))[0]) if len(hits) else None,
                )
            )
        if cond in ("estimated_hidden", "hidden_clean", "cluster", "small"):
            np.savez(
                folder / f"tr_{cond}_{seed}.npz",
                rows=np.array([r for r, v in tr]),
                steps=np.array([v for r, v in tr]),
            )
    print(seed, flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        rows = sum(pool.map(test, DEV), [])
    save(HERE / "adaptive" / ("dev_" + sys.argv[1] + ".json"), rows)
