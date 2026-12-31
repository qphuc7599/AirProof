"""One nominal execution per held-out seed. No source or detector scores."""
from common import HERE, ROOT, read, check
import extension_transport as tr
from concurrent.futures import ProcessPoolExecutor
from airproof.config import with_overrides
import sys, psutil

base = HERE / "event"
plan = read(base / "transport_design.json")
fresh = plan["fresh"]
folder = base / "transport"
cache = ROOT / "build/event_selection"
check(len(set(fresh)) == 12 and not set(fresh).intersection(
    tr.seeds + tr.fresh + read(HERE / "extension/confirmation/design.json")["fresh"]
    + read(HERE / "protocol.json")["S3_seeds"]), "seed reuse")
check(read(base / "seed_check.json")["seeds"] == [plan["smoke_seed"], *fresh], "registry")
tr.dst, tr.cache = folder, cache

def main():
    if sys.argv[1] == "smoke":
        cfg = with_overrides(tr.old._config(tr.reg, "severe_clean"),
                             {"world.agents":32,"world.steps":64,"attack.start_epoch":50})
        info, _ = tr.simulate(cfg, plan["smoke_seed"])
        print(info["used"], info["metrics"])
        return
    token = tr.seal(folder, dict(seeds=fresh),
                    ["event_transport.py","event/transport_design.json","event/seed_check.json"])
    n = int(sys.argv[1])
    if n:
        check(psutil.virtual_memory().available/2**30 > 3+1.5*n, "worker memory")
        with ProcessPoolExecutor(max_workers=n) as pool:
            list(pool.map(tr.job, [(s,token) for s in fresh]))

if __name__ == "__main__":
    main()
