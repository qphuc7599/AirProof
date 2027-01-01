"""Audit primary endpoints from reconstructed templates and matched inputs, without fitting the detector."""

from common import check, read, sha
from guard_audit import reconstruct
from guard_inputs import configure, prior, base, fresh
from scoring import digest
from adaptive_run import panels
import numpy as np
from concurrent.futures import ProcessPoolExecutor


def compare(q, y, m, flag, score, pred=None):
    idx = m & flag
    true = m & (y >= q)
    count = int(np.count_nonzero(true & idx))
    hits = np.flatnonzero(np.any(true & idx, axis=1))
    delay = int(hits[0] - np.flatnonzero(np.any(true, axis=1))[0]) if hits.size else None
    check(
        (int(m.sum()), int(true.sum()), count, int(idx.sum() - count), delay)
        == tuple(score[k] for k in ("n", "events", "tp", "fp", "since_event")),
        "counts",
    )
    if pred is not None:
        check(
            np.isclose(np.linalg.norm(pred[m] - y[m]) ** 2, score["sse"], rtol=1e-11, atol=1e-10),
            "squared error",
        )


def run(seed):
    configure()
    cfg, refs, alt, weather, _, _, _, meta, b = prior.generate(seed)
    count = 0
    for src in ("hidden", "absent"):
        x = b["hidden" if src == "hidden" else "nominal"]
        y = x[48:]
        q = float(np.percentile(x[:48], 95))
        p, c = prior.path(seed, src, "negative")
        check(sha(c) == read(p)["cache"], "AP cache")
        val = np.clip(x[b["t"], b["z"]] + b["noise"] - 12 * b["affected"], -50, 50)
        for prefix in ("", "estimated_"):
            j = read(base / "results" / (prefix + src + "_negative") / f"{seed}.json")
            bg = (
                panels(cfg, alt if src == "hidden" else refs, weather, seed)[2]
                if prefix
                else b["prior"][48:]
            )
            check(
                (j["background"], j["selection"], j["world"], j["payload"], j["threshold"])
                == (digest(bg), meta["selected_hash"], digest(x), digest(val), q),
                "inputs",
            )
            for clock, v in j["clock"].items():
                with np.load(c) as cache:
                    ap = cache[clock]
                check(digest(ap) == read(p)["scores"][clock]["prediction"], "AP")
                reference = bg if prefix else ap
                for method in ("sparse", "profile", "guard"):
                    inc = reconstruct(v[method], j["stencil"])
                    alarm = (inc >= 4) & (bg + inc >= q)
                    pred = (
                        bg + inc
                        if prefix
                        else np.where(inc < 4, ap, np.maximum(ap, np.minimum(bg + inc, ap + 36)))
                    )
                    for area, m in (
                        ("grid", np.ones_like(b["foot"][48:])),
                        ("local", b["foot"][48:]),
                    ):
                        compare(q, y, m, pred >= q, v["scores"][method][area], pred)
                        compare(q, y, m, alarm, v["scores"][method + "_alarm"][area])
                        compare(
                            q, y, m, alarm & (reference < q), v["scores"][method + "_new"][area]
                        )
                        count += 3
    return count


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        count = sum(pool.map(run, fresh))
    check(count == 1728, "audit count")
    print(count, "score records verified")
