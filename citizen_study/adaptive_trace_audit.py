"""Post hoc diagnosis from saved proposals only. Do not modify registered outcomes."""

from common import HERE, read, check
from scoring import digest
from adaptive_field import decide
from followup_field import dictionary
from collections import Counter
import numpy as np
from scipy.stats import binomtest

p = HERE / "adaptive/results"


def verify():
    plan = read(p / "manifest.json")
    for case in plan["cases"]:
        count = Counter()
        for seed in plan["seeds"]:
            job = read(p / case / f"{seed}.json")
            shapes, bank = dictionary(True, tuple(job["stencil"]))
            for clock in ("live", "reconstructed"):
                body = job["clock"][clock]
                arrays = {
                    mode: np.zeros((624, 1024)) for mode in ("early", "plain", "adaptive", "sparse")
                }
                for d in body["proposals"]:
                    (
                        now,
                        strength,
                        cross,
                        total,
                        bad,
                        severe,
                        support,
                        cells,
                        fresh,
                        halo,
                        area,
                        age,
                        amp,
                        y,
                        x,
                        k,
                        rank,
                        ext,
                        conflict,
                        bias,
                        shared,
                        loo,
                    ) = d
                    h, w = shapes[k]
                    check(
                        h * w == area and 0 <= y <= 32 - h and 0 <= x <= 32 - w and 0 <= amp <= 8,
                        "geometry",
                    )
                    rr = np.arange(max(0, y - 18), min(32, y + 19))
                    cc = np.arange(max(0, x - 18), min(32, x + 19))
                    xy = np.ix_(rr, cc)
                    value = np.minimum(36, bank[k, age][np.ix_(rr - y + 24, cc - x + 24)] * amp)
                    for mode, a in arrays.items():
                        if decide(d, mode):
                            a[now].reshape(32, 32)[xy] = value
                    if clock == "live" and (
                        162 <= now < 180
                        if case in ("small", "estimated_small")
                        else 288 <= now < 312
                    ):
                        count["proposed"] += 1
                        count["early"] += int(decide(d, "early"))
                        count["sparse"] += int(decide(d, "sparse"))
                        if decide(d, "plain"):
                            count["plain"] += 1
                            count["conflict"] += conflict
                            count["severe"] += int(severe > 0)
                            count["adaptive"] += int(decide(d, "adaptive"))
                for mode, a in arrays.items():
                    check(digest(a) == body["hashes"][mode], f"{case} {clock} {mode} {seed}")
        if case in (
            "hidden_clean",
            "estimated_hidden",
            "small",
            "cluster",
            "hidden_negative",
            "hidden_positive",
            "estimated_cluster",
        ):
            print(case, dict(count))
    print("Rebuilt 1728 increment arrays from proposals. Every digest matches.")
    for c in ("cluster", "large_bias"):
        for baseline in ("H_alarm", "previous_alarm"):
            delta = []
            for seed in plan["seeds"]:
                scores = read(p / c / f"{seed}.json")["clock"]["live"]["scores"]
                delta.append(scores[baseline]["grid"]["fp"] - scores["sparse_alarm"]["grid"]["fp"])
            print(
                c,
                baseline,
                sum(delta) / len(delta),
                binomtest(
                    sum(x > 0 for x in delta),
                    sum(x != 0 for x in delta),
                    0.5,
                    alternative="greater",
                ).pvalue,
            )


if __name__ == "__main__":
    verify()
