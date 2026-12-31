"""Independent recomputations from published cells and world scores."""

from common import HERE, ROOT, read, check, save, identity, sha
from collections import defaultdict
from statistics import mean, stdev
from math import sqrt, isclose, comb
from scipy.stats import t
import csv

D = HERE / "extension"


def load(base, name):
    with (base / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def close(a, b):
    check(isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-11), f"not equal {a} {b}")


def verify_ci(values, row):
    x = [float(v) for v in values if v != ""]
    check(len(x) == int(row["n"]), "interval denominator")
    if not x:
        return
    mu = mean(x)
    close(mu, row["mean"])
    if len(x) > 1:
        half = t.isf(0.025, len(x) - 1) * stdev(x) / sqrt(len(x))
        close(mu + half, row["high"])
        close(mu - half, row["low"])


def check_alarms(D):
    for stage in ("hidden", "transport"):
        for path, value in read(D / stage / "manifest.json")["files"].items():
            check(sha(ROOT / path) == value, "invalid " + path)
    fresh = read(D / "design.json")["fresh"]
    historical = read(HERE / "protocol.json")
    check(
        len(set(fresh)) == 12
        and not set(fresh) & set(historical["joint_seeds"] + historical["S3_seeds"]),
        "overlap",
    )
    q = D / "hidden"
    w = load(q, "worlds")

    def key(r):
        return tuple(r[k] for k in ["source", "mode", "clock", "scope"])

    M = {(*key(r), r["method"], int(r["seed"])): r for r in w}
    check(len(w) == len(M) == 2160, "hidden matrix")
    for r in w:
        n, N, T, F = (int(r[k]) for k in ("n", "events", "tp", "fp"))
        check(0 <= T <= N <= n and 0 <= F <= n - N, "detection")
        for k, num, den in [("recall", T, N), ("fpr", F, n - N), ("precision", T, T + F)]:
            if den:
                close(r[k], num / den)
            else:
                check(not r[k], "zero denominator")
    for r in load(q, "summary"):
        group = [M[(*key(r), r["method"], s)] for s in fresh]
        verify_ci([v[r["metric"]] for v in group], r)
        for k in ("events", "tp", "fp"):
            close(r[k], sum(int(v[k]) for v in group))
    pairs = load(q, "paired")
    check(len(pairs) == 432, "hidden pairing")
    for v in pairs:
        for k in ("tp", "fp", "recall", "fpr"):
            if v[k]:
                a, b = [float(M[(*key(v), m, int(v["seed"]))][k]) for m in ["union", "twin"]]
                close(a - b, v[k])
    P = read(q / "primary.json")

    def added(src, mode, scope, k):
        return [float(v[k]) for v in pairs if key(v) == (src, mode, "live", scope)]

    gain = added("hidden", "clean", "footprint", "recall")
    verify_ci(gain, P["live_gain"])
    wins = sum(v > 0 for v in gain)
    n = sum(v != 0 for v in gain)
    p = sum(comb(n, i) for i in range(wins, n + 1)) / (2**n)
    close(p, P["p_sign"])
    lower = mean(gain) - t.isf(0.05, 11) * stdev(gain) / sqrt(12)
    close(lower, P["live_gain"]["lower95"])
    ok = mean(gain) >= 0.20 and lower > 0 and p < 0.05
    for mode in ["clean", "negative", "positive"]:
        values = added("absent", mode, "global_grid", "fpr")
        upper = mean(values) + t.isf(0.05, 11) * stdev(values) / sqrt(12)
        close(upper, P["added_fpr"][mode]["upper95"])
        ok = ok and upper < 0.002
    ok = ok and not any(s == "absent" or m == "clean" for _, s, m in P["solver_flags"])
    check(ok == P["decision"], "decision")
    print("Verified 2160 alarm scores, 432 contrasts and decision", P["decision"])


def verify_replays():
    """Match every intervention to the nominal selection and recompute both-rule tables."""
    limits = dict(max_contact_direction_bytes=1024, max_control_direction_bytes=128,
                  max_raw_buffer_bytes=18432, max_release_buffer_bytes=6144,
                  max_live_tokens=4, max_live_copies=4, token_violations=0,
                  audit_capacity_rejected=0)
    base = D / "confirmation"
    expected = {}
    for stage in (D, base):
        token = sha(stage / "transport/manifest.json")
        for seed in read(stage / "design.json")["fresh"]:
            transport = read(stage / "transport" / f"{seed}.json")
            m = transport["metrics"]
            check(transport["seed"] == seed and transport["lock"] == token, "trace lock")
            check(all(0 <= m[k] <= v for k, v in limits.items()), "transport")
            check(m["receipt_issued"] == m["audit_terminal_issued"]
                  and transport["peak_spent"] <= 83200, "receipts or processing")
            for src in ("hidden", "absent"):
                for mode in ("clean", "negative", "positive"):
                    record = read(stage / "hidden" / src / mode / f"{seed}.json")
                    check(all(record[k] == transport[k] for k in ("seed", "trace", "selected_hash"))
                          and record["diagnostics"]["used"] == transport["used"], "replay")
                    if stage != base:
                        continue
                    for clock in ("live", "reconstructed"):
                        scores = record["detections"][clock]
                        for scope in ("global_grid", "footprint"):
                            for action in ("alarm", "union"):
                                for metric in ("tp", "fp", "recall", "fpr", "precision"):
                                    a, b = [scores[p + action][scope][metric] for p in ("first_", "")]
                                    if metric in ("tp", "fp"):
                                        check(b <= a, "non-nested counts")
                                    delta = b - a if a is not None and b is not None else None
                                    key = (src, mode, clock, scope, action, metric, str(seed))
                                    expected[key] = (a, b, delta)
    groups = defaultdict(list)
    fields = ("source", "mode", "clock", "scope", "action", "metric")
    for row in load(base, "rule_pairs"):
        key = tuple(row[k] for k in fields)
        vals = expected.pop((*key, row["seed"]))
        for k, value in zip(("first", "confirmed", "delta"), vals):
            if value is None:
                check(row[k] == "", "missing ratio")
            else:
                close(row[k], value)
        groups[key].append(vals)
    check(not expected and len(groups) == 240, "rule matrix")
    for row in load(base, "rule_contrasts"):
        pairs = groups.pop(tuple(row[k] for k in fields))
        for i, k in enumerate(("first", "confirmed")):
            observed = [v[i] for v in pairs if v[i] is not None]
            if observed:
                close(row[k], mean(observed))
            else:
                check(row[k] == "", "empty mean")
        verify_ci([v[2] for v in pairs if v[2] is not None], row)
    check(not groups, "missing rule summary")
    print("Verified 24 nominal transports, 144 replays and 2880 rule pairs.")


def recompute():
    verify_replays()
    check_alarms(D)
    check_alarms(D / "confirmation")
    historical = read(HERE / "protocol.json")
    check(
        not set(read(D / "design.json")["fresh"])
        & set(read(D / "confirmation/design.json")["fresh"]),
        "cross-stage overlap",
    )
    q = D / "physics"
    for path, value in read(q / "manifest.json")["files"].items():
        check(sha(ROOT / path) == value, "physics source")

    rows = load(q, "worlds")

    def select(r):
        return tuple(r[k] for k in ("condition", "clock", "area"))

    W = {(*select(r), r["arm"], r["seed"]): r for r in rows}
    check(len(rows) == len(W) == 2160, "physics matrix")
    for r in load(q, "summary"):
        verify_ci(
            [W[(*select(r), r["name"], str(s))][r["metric"]] for s in historical["joint_seeds"]], r
        )
    effects = defaultdict(list)
    for r in load(q, "paired"):
        a, b = [W[(*select(r), k, r["seed"])][r["metric"]] for k in r["contrast"].split("-")]
        if a and b:
            close(float(a) - float(b), r["difference"])
        else:
            check(r["difference"] == "", "missing support")
        effects[(*select(r), r["contrast"], r["metric"])].append(r["difference"])
    for r in load(q, "contrasts"):
        verify_ci(effects[(*select(r), r["name"], r["metric"])], r)
    check(sum(map(len, effects.values())) == 7200, "missing contrasts")
    print("Verified 2160 physics rows and 7200 pairs.")


if __name__ == "__main__":
    recompute()
    paths = [
        p for p in D.rglob("*") if p.suffix in (".json", ".csv") and p.name != "integrity.json"
    ]
    if (D / "integrity.json").exists():
        check(read(D / "integrity.json") == identity(paths), "published artifact mismatch")
    else:
        save(D / "integrity.json", identity(paths))
