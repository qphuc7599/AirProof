"""Check the local historical study registries and actual job identifiers."""

from common import ROOT, HERE, read, check, save, identity
import os, re

p = read(HERE / "guard/transport_design.json")
seeds = [p["smoke_seed"], *p["fresh"]]
rx = re.compile(rb"(?<![\d.])(?:" + b"|".join(str(x).encode() for x in seeds) + rb")(?!\d)")
counts = {}
hits = []
errors = []
for tree in ["configs", "reports", "results", "scripts", "airproof", "tests", "artifacts", "data"]:
    count = 0
    for root, dirs, files in os.walk(
        ROOT.parent / tree, onerror=lambda e: errors.append(str(e.filename).split(os.sep)[-1])
    ):
        for name in dirs + files:
            if rx.search(name.encode()):
                hits.append(name)
        for name in files:
            path = ROOT.parent / tree / os.path.relpath(root, ROOT.parent / tree) / name
            if not (
                name.endswith((".yaml", ".yml", ".py", ".json", ".toml"))
                or (
                    name.endswith((".csv", ".jsonl", ".md", ".txt"))
                    and re.search("seed|registr|manifest|protocol|world|pilot", name, re.I)
                )
            ):
                continue
            try:
                with path.open("rb") as f:
                    tail = b""
                    while block := f.read(1024**2):
                        if rx.search(tail + block):
                            hits.append(path.relative_to(ROOT.parent).as_posix())
                            break
                        tail = block[-16:]
                count += 1
            except OSError:
                errors.append(name)
    counts[tree] = count
for target in [
    *list((HERE / "extension").rglob("*.json")),
    *list((HERE / "followup").rglob("*.json")),
    *list((HERE / "entrant").rglob("*.json")),
    *list((HERE / "adaptive").rglob("*.json")),
    *list((HERE / "negative").rglob("*.json")),
    *list((HERE / "event").rglob("*.json")),
    HERE / "protocol.json",
    HERE / "extension/design.json",
    HERE / "extension/seed_check.json",
    HERE / "seed_check.json",
    *list((HERE / "evidence").rglob("*.json")),
]:
    if rx.search(target.read_bytes()):
        hits.append(target.name)
print(counts, hits[:10], set(errors))
check(len(set(seeds)) == 13 and not hits, "seed conflict")
save(
    HERE / "guard/seed_check.json",
    dict(
        seeds=seeds,
        counts=counts,
        unreadable=sorted(set(errors)),
        collisions=hits,
        registries=identity((ROOT / "configs").rglob("*seed*.json")),
        scope="Local history before experiments, not a guarantee against unrecorded use. Directory and job names, JSON, YAML, Python, TOML and named registry/protocol/world/seed tables.",
    ),
)
