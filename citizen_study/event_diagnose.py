"""Post-hoc diagnostic of a missed episode. Reconstruct only sensor support and log the failed checks."""

from common import HERE, check, read, save
import event_inputs as inp
import event_field as ef
import numpy as np
import sys, inspect


def diagnose():
    seed = 2087365107
    *_, b = inp.generate(seed)
    t, z, u, a = b["t"] - 48, b["z"], b["uid"], b["a"] - 48
    vals = np.clip(b["hidden"][t + 48, z] + b["noise"], -50, 50)
    starts, line = inspect.getsourcelines(ef.estimate)
    stop = line + next(i for i, v in enumerate(starts) if "if accepted:" in v)
    rows = []

    def trap(frame, event, arg):
        if frame.f_code is not ef.estimate.__code__:
            return
        if event == "line" and frame.f_lineno == stop:
            x = frame.f_locals
            ids = x["nearby"]
            rows.append(
                dict(
                    epoch=int(x["now"] + 48),
                    users=len(ids),
                    strong=len(x["strong"]),
                    folds=len(set(x["fold"][ids])),
                    cells=len(set(x["z"][ids])),
                    age=int(x["now"] - x["recent"]),
                    gain=x["gain"],
                    accepted=bool(x["accepted"]),
                )
            )
        return trap

    sys.settrace(trap)
    try:
        _, log = ef.estimate(b["prior"][48:], t, z, u, a, vals)
    finally:
        sys.settrace(None)
    doc = read(HERE / f"event/results/hidden_clean/{seed}.json")
    check(log == doc["clocks"]["live"]["fit"] and len(log) == len(rows), "diagnostic mismatch")
    save(
        HERE / "event_descriptive/missed.json",
        dict(seed=seed, case="hidden_clean", clock="live", proposals=rows),
    )
    print([r for r in rows if r["epoch"] <= 359])


if __name__ == "__main__":
    diagnose()
