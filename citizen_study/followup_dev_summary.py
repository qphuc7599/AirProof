"""Summarize a finite development grid without consulting the held-out worlds."""

from common import HERE, read
from statistics import mean
from collections import defaultdict

if __name__ == "__main__":
    combos = defaultdict(list)
    base = HERE / "followup"
    for entry in ("development.json", "development_strict.json"):
        p = base / entry
        if p.exists():
            for row in read(p):
                combos[entry, row["scan"], row["stage"], row["case"]].append(row)
    for (name, scan, stage, case), rs in sorted(combos.items()):
        if stage not in [3, 5]:
            continue
        hits = [r["delay"] for r in rs if r["delay"] is not None]
        a, b = [sum(r[k] for r in rs) for k in ("tp", "fp")]
        recall = [
            r["local_tp"] / r["local_n"]
            for r in rs
            if r["local_n"] and case in ("hidden_clean", "small")
        ]
        print(
            name,
            scan,
            stage,
            case,
            "rec",
            round(mean(recall), 3) if recall else None,
            "delay",
            round(mean(hits), 2) if hits else None,
            "found",
            len(hits),
            "tp",
            a,
            "fp",
            b,
            "precision",
            round(a / (a + b), 2) if a + b else None,
        )
