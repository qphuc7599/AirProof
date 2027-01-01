from common import HERE, read, save
from guard_field import decide
from collections import Counter
from statistics import mean
from event_report import interval
from math import sqrt

base = HERE / "guard"
p = base / "results"
result = {}
for prefix in ("", "estimated_"):
    checks = []
    causes = Counter()
    for seed in read(p / "manifest.json")["seeds"]:
        b = read(p / (prefix + "hidden_negative") / f"{seed}.json")["clock"]["live"]
        clean = read(p / (prefix + "hidden_clean") / f"{seed}.json")["clock"]["live"]
        r = {v[0]: v for v in b["guard"]}
        for i in range(288, 312):
            d = r.get(i)
            stage = (
                "not_proposed"
                if d is None
                else "accepted"
                if decide(d)
                else "no_new_witness"
                if len(d) > 22 and d[22] == 0
                else "margin"
                if d[3] <= 36 or d[17] < 25
                else "dissent"
                if d[5] or d[4] > d[6] // 10 or d[18]
                else "other"
            )
            causes[stage] += 1
        a = b["scores"]
        g = a["guard_alarm"]["local"]
        s = clean["scores"]["guard_alarm"]["local"]
        check = dict(
            seed=seed,
            recall_gap=(g["tp"] - s["tp"]) / g["events"],
            public_rmse_gain=sqrt(a["public_physics"]["local"]["sse"] / 384)
            - sqrt(a["guard"]["local"]["sse"] / 384),
            first_true=g["first"] - g["since_event"],
            grid_alarm_fp=a["guard_alarm"]["grid"]["fp"],
        )
        checks.append(check)
    result[prefix + "hidden_negative"] = {
        "decision_hours": dict(causes),
        "worlds": checks,
        "intervals": {
            k: interval([row[k] for row in checks])
            for k in ("recall_gap", "public_rmse_gain", "first_true")
        },
    }
    print(result[prefix + "hidden_negative"]["intervals"], causes)
save(base / "descriptive.json", result)
