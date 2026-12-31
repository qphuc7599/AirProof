"""Apply registered S3 analysis unchanged, remapping just its data directory."""

import analysis
from common import HERE, check, read, sha, save
import audit_results


def verify_inputs():
    new = HERE / "evidence/S3_corrected"
    old = HERE / "invalid_clock/S3"
    fields = [
        "config",
        "capacity",
        "generated",
        "delivered",
        "delivery",
        "timely",
        "selected",
        "selected_scored",
        "wire",
        "stream",
        "used",
        "stations",
        "failure_rate",
    ]
    comparisons = []
    for seed in analysis.plan["S3_seeds"]:
        a, b = [read(folder / f"{seed}.json") for folder in [old, new]]
        for k in ["seed", "truth", "public", "trace", "streams"]:
            check(a[k] == b[k], k)
        for arm in b["arms"]:
            x, y = a["arms"][arm], b["arms"][arm]
            for f in fields:
                check(x.get(f) == y.get(f), f)
            for clock in ["live", "reconstructed"]:
                for f in ["n", "events", "threshold"]:
                    check(x["metrics"][clock][f] == y["metrics"][clock][f], f)
        comparisons.append(
            dict(
                seed=seed,
                invalid_sha=sha(old / f"{seed}.json"),
                corrected_sha=sha(new / f"{seed}.json"),
            )
        )
    save(HERE / "evidence/clock_check.json", dict(compared=fields, seeds=comparisons))


class Redirect:
    def __truediv__(self, stage):
        return HERE / "evidence" / ("S3_corrected" if stage == "S3" else stage)


if __name__ == "__main__":
    verify_inputs()
    analysis.E = Redirect()
    analysis.export("S3")
    audit_results.audit("S3")
