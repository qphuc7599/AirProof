"""Schedule scored seeds exactly once after their six AP controls exist."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
import psutil
from common import check
from adaptive_run import fresh, job, seal, base, cases


def ready(s):
    return all(
        (base / "core" / src / mode / f"{s}.json").is_file()
        for src, mode in (c.split("_") for c in cases[:6])
    )


if __name__ == "__main__":
    limit = int(sys.argv[1])
    check(1 <= limit <= 6, "worker count")
    lock = seal()
    pending = list(fresh)
    end = time.monotonic() + 7200
    active = {}
    with ProcessPoolExecutor(max_workers=limit) as pool:
        while pending or active:
            for seed, future in list(active.items()):
                if future.done():
                    future.result()
                    del active[seed]
            if pending:
                check(time.monotonic() < end, "timeout awaiting AP dependencies or RAM")
                free = psutil.virtual_memory().available / 2**30
                if ready(pending[0]) and len(active) < limit and free > 4.6:
                    seed = pending.pop(0)
                    print("Dispatch", seed, round(free, 1), flush=True)
                    active[seed] = pool.submit(job, (seed, lock))
            if pending or active:
                time.sleep(15)
