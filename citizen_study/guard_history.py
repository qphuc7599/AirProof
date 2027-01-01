"""Post-lock diagnostics. Replay historical -12 with archived AP and old decisions only."""

from common import HERE, ROOT, read, check, sha, save
from adaptive_run import configure, prior, fresh, base, replay
from guard_field import repair, offsets, field
from followup_run import assess
from scoring import digest
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def job(seed):
    configure()
    cfg, r, s, w, m, _, _, meta, b = prior.generate(seed)
    x, mask, v = replay(b, "hidden_negative", m.transition)
    bg = b["prior"][48:]
    t, z, u, a = b["t"] - 48, b["z"], b["uid"], b["a"] - 48
    path = base / "results/hidden_negative" / f"{seed}.json"
    j = read(path)
    p, c = prior.path(seed, "hidden", "negative")
    check(
        j["ap"] == sha(p)
        and read(p)["cache"] == sha(c)
        and (j["world"], j["payload"], j["background"], j["selection"], j["transport"])
        == (digest(x), digest(v), digest(bg), meta["selected_hash"], meta["trace"]),
        "history",
    )
    row = dict(seed=seed, original=sha(path), clocks={})
    for lag, clock in ((0, "live"), (6, "reconstructed")):
        saved = j["clock"][clock]
        o = offsets(bg, t, z, a, v, lag)
        # Recover any old decision outside the active routing mask.
        from negative_audit import reconstruct

        old = reconstruct(saved["proposals"], j["stencil"])
        check(digest(old) == saved["hashes"]["sparse"], "old trace")
        traces = repair(bg, t, z, u, a, v, lag, tuple(j["stencil"]), o)
        h = field([(d, v) for d, v, _ in traces], bg)
        h[o == 0] = old[o == 0]
        with np.load(c) as cache:
            ap = cache[clock]
        check(digest(ap) == read(p)["scores"][clock]["prediction"], "old AP")
        result = assess(x, mask, bg, {"sparse": old, "guard": h}, ap, {})
        for key in ("sparse_alarm", "sparse", "AP", "public_physics"):
            check(saved["scores"][key] == result[key], key)
        row["clocks"][clock] = dict(
            scores=result,
            increment=digest(h),
            repaired=[d for d, _, _ in traces],
            route=np.flatnonzero(o).tolist(),
        )
    return row


if __name__ == "__main__":
    for p, h in read(base / "checksums.json").items():
        check(sha(ROOT / p) == h, p)
    with ProcessPoolExecutor(2) as pool:
        save(HERE / "guard/historical.json", list(pool.map(job, fresh)))
