"""Prospective fresh stress replication. Use a separate interpreter from joint.py."""

from common import HERE, ROOT, activate, read, sha, save, check, lock

activate("stress")
from scoring import digest, evaluate
from airproof import v5_stress as v
from airproof.simulator import generate_world
from airproof.config import config_hash, with_overrides
from airproof.v5_estimator import EstimatorConfig
from airproof.rng import seed_map
import platform, yaml, sys, time, scipy, hashlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor

plan = read(HERE / "protocol.json")
seeds = plan["S3_seeds"]
audit = read(HERE / "seed_check.json")
check(
    audit["seeds"] == [plan["smoke_seed"], *seeds]
    and len(set(seeds)) == 12
    and not audit["collisions"],
    "seed registry",
)
m = read(HERE / "stress_history.json")
check(not set(seeds) & set(m["seeds"]), "historical overlap")
params = EstimatorConfig(**m["selected_config"])
v.validate_selected(params)
protocol = yaml.safe_load((ROOT / "configs/v5/protocol.yaml").read_text())
base = yaml.safe_load((ROOT / protocol["historical_configuration"]).read_text())
for k in ["scale", "transport"]:
    base[k] = protocol[k]
cases = {
    c.bandwidth: c
    for c in v.stress_matrix()
    if c.name in ("baseline", "bandwidth_512", "bandwidth_2048")
}
out = HERE / "evidence" / "S3_corrected"


def predict(public, ops, refs, records, arrivals, side):
    # Reproduce score_case: references as data and in the public center.
    check(
        len(arrivals) == len(records)
        and all(0 <= arrivals[r.nullifier] - r.epoch <= 6 for r in records),
        "late or duplicate",
    )
    arrivals = dict(arrivals)
    arrivals.update({r.nullifier: r.direct_arrival for r in refs})
    last = public[-1]
    tail = []
    for _ in range(params.lag):
        last = np.asarray(ops[-1] @ last).ravel()
        tail.append(last)
    ans = v.estimate_public_field(
        np.concatenate([public, tail]),
        v.grid_coordinates(side),
        [*records, *refs],
        params,
        arrival_map=arrivals,
        spatial_laplacian=v.grid_laplacian(side),
        transitions=list(ops) + [ops[-1]] * params.lag,
    )
    d = ans.diagnostics
    check(
        d["assimilated_records"] == len(refs) + len(records) and d["retrospective_records"] == 0,
        "incorrect record count",
    )
    return (ans.live[: len(public)], ans.reconstructed[: len(public)]), d["solver_failure_rate"]


def aligned(truth, pair):
    check(all(a.shape == truth.shape for a in pair), "full clocks required")
    scores = evaluate(truth, tuple(a[48:] for a in pair))
    for name, a in zip(("live", "reconstructed"), pair, strict=True):
        check(scores[name]["prediction"] == digest(a[48:672]), "prediction clock")
        reference = v.prediction_metrics(truth[48:], a[48:], np.repeat(np.arange(4), 256))
        check(abs(scores[name]["rmse"] - reference["rmse"]) < 1e-10, "score clock")
    return scores


def run(seed, smoke=False):
    config = base
    if smoke:
        config = with_overrides(
            base,
            {"world.grid_side": 8, "world.steps": 56, "world.agents": 24, "attack.start_epoch": 50},
        )
        config["scale"] = {**base["scale"], "acquisition_epochs": 56, "agents": 24}
    side = config["world"]["grid_side"]
    cfg = v.configuration_for_stress(config, cases[1024])
    w = generate_world(cfg, seed)
    world, _ = v.transform_world(w, cfg, cases[1024])
    del w
    public, ops, _ = v.prepare_stress_public(world, cfg, cases[1024])
    trace = v.generate_transport_trace(cfg, seed)
    refs = world.reference_observations
    check(
        len(refs) == 16 * len(public) and all(r.epoch == r.direct_arrival for r in refs),
        "station support",
    )
    rows = {}
    zero = None
    for cap in (512, 1024, 2048):
        cfg = v.configuration_for_stress(config, cases[cap])
        tr = v.simulate_transport(trace, world.observations, cfg)
        rec, sched, _ = v.select_arrived(world, tr.raw_arrivals, cfg, fairness=True)
        check(
            not sched["feasible_floor_violations"]
            and tr.metrics["max_contact_direction_bytes"] <= cap,
            "capacity",
        )
        arrivals = {r.nullifier: tr.raw_arrivals[r.nullifier] for r in rec}
        if cap == 512:
            check(not tr.raw_arrivals and not rec, "structural starvation")
        stats = dict(
            config=config_hash(cfg),
            capacity=cap,
            generated=len(world.observations),
            delivered=len(tr.raw_arrivals),
            delivery=len(tr.raw_arrivals) / len(world.observations),
            timely=sum(
                tr.raw_arrivals.get(r.nullifier, 9999) <= r.epoch + 6 for r in world.observations
            ),
            selected=len(rec),
            selected_scored=sum(r.epoch >= 48 for r in rec),
            wire=tr.metrics["total_wire_bytes"],
            stream=hashlib.sha256(
                "".join(f"{r.nullifier}/{arrivals[r.nullifier]}|" for r in rec).encode()
            ).hexdigest(),
        )
        for name, records, ar in [(str(cap), rec, arrivals)] + (
            [("drop", [], {})] if cap == 1024 else []
        ):
            pair, rate = predict(public, ops, refs, records, ar, side)
            if name == "512":
                zero = pair
            if name == "drop":
                check(all(np.array_equal(x, y) for x, y in zip(pair, zero)), "capacity confounding")
            if not smoke:
                rows[name] = dict(
                    **stats,
                    used=len(records),
                    stations=len(refs),
                    failure_rate=rate,
                    metrics=aligned(world.truth, pair),
                )
            elif name == "1024":
                original = v.score_case(
                    world, public, ops, cfg, params, np.zeros_like(world.truth, dtype=bool)
                )[0]
                for k, a in zip(["live", "reconstructed"], pair):
                    check(
                        abs(np.mean((world.truth[48:] - a[48:]) ** 2) ** 0.5 - original[k]["rmse"])
                        < 1e-10,
                        "historical scorer",
                    )
                check(len(records) > 0, "smoke no delivery")
        del tr
    if smoke:
        return
    rows["public"] = dict(used=0, failure_rate=0.0, metrics=aligned(world.truth, (public, public)))
    return dict(
        seed=seed,
        truth=digest(world.truth),
        public=digest(public),
        trace=trace.trace_hash,
        streams=seed_map(seed),
        arms=rows,
    )


def job(spec):
    seed, token = spec
    path = out / f"{seed}.json"
    if path.exists():
        prev = read(path)
        check(prev["seed"] == seed and prev["lock"] == token, "stale job")
        return seed
    t = time.monotonic()
    result = run(seed)
    save(path, dict(**result, lock=token, seconds=time.monotonic() - t))
    print(seed, "complete", round(time.monotonic() - t), flush=True)
    return seed


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        run(plan["smoke_seed"], True)
        print("stress smoke passed")
    else:
        files = [
            HERE / f
            for f in [
                "common.py",
                "stress.py",
                "CORRECTION.md",
                "scoring.py",
                "protocol.json",
                "stress_history.json",
                "seed_check.json",
                "analysis.py",
            ]
        ]
        files += [
            ROOT / "configs/v5/protocol.yaml",
            ROOT / protocol["historical_configuration"],
            *sorted((ROOT / "airproof").glob("*.py")),
            *sorted((HERE / "restore/stress").rglob("*.py")),
        ]
        token = lock(
            out,
            files,
            dict(
                seeds=seeds,
                python=platform.python_version(),
                numpy=np.__version__,
                scipy=scipy.__version__,
                primary=plan["primary"],
            ),
        )
        if sys.argv[1] != "lock":
            with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
                print(list(pool.map(job, [(s, token) for s in seeds])))
