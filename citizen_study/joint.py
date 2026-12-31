"""Four numerical arms. Only the scoring module receives labels."""

from replay import old, reg, seeds, history, selected, cache, out
from common import H, HERE, ROOT, check, sha, read, save, lock
from scoring import digest, evaluate
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import os, sys, time, platform
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import lsq_linear
from airproof.field import grid_laplacian
from airproof.rng import rng_streams
from airproof.v6_residual_dynamics import public_residual_forcing
from airproof.v6_covariance_forcing_runner import _predict_one
from airproof.v6_numerical_experiment import prepare_public
from airproof.simulator import generate_world

base = old._estimator(reg)
cal = read(ROOT / reg["sources"]["innovation_calibration"])
scale = cal["innovation_scales"]["world_cross_fitted_covariance"]
check(not set(cal["calibration_worlds"]) & set(seeds), "calibration overlap")
protocol = read(HERE / "protocol.json")
check(protocol["joint_seeds"] == seeds, "seed list")


def backbone(refs, weather, cfg, seed):
    from types import SimpleNamespace

    view = SimpleNamespace(reference_observations=refs, public_meteorology=weather, seed=seed)
    return prepare_public(view, cfg)[0]


def advance(initial, F, u):
    y = np.empty_like(u, dtype=float)
    last = initial
    for i, forcing in enumerate(u):
        last = F @ last + forcing
        y[i] = last
    check((y >= 0).all(), "negative prediction")
    return y


def fitted(prefix):
    # Two nonnegative coefficients on self and neighbour average (with reflecting boundaries).
    check(prefix.shape == (48, 1024), "training horizon")
    eye = sparse.eye(1024, format="csr")
    smooth = eye - grid_laplacian(32) / 4
    m = prefix.mean(axis=0)
    x = prefix[:-1] - m
    y = prefix[1:] - m
    X = np.column_stack([x.ravel(), (smooth @ x.T).T.ravel()])
    a, b = lsq_linear(X, y.ravel(), bounds=(0, np.inf)).x
    a, b = np.array([a, b]) * min(1.0, 0.98 / max(a + b, 1e-12))
    F = a * eye + b * smooth
    # Keep additive input nonnegative and fixed after calibration.
    u = np.tile(np.maximum(m - F @ m, 0.0), (630, 1))
    return F, u, dict(self_weight=float(a), neighbour_weight=float(b), fit_prefix=digest(prefix))


def solve(center, prev, F, u, records, arrivals, forward=False):
    residual = public_residual_forcing(center, [F] * len(center), u, previous_public=prev)
    if forward:
        check(np.max(abs(residual)) < 1e-11, "double forcing")
        residual.fill(0.0)
    live, recon, diag = _predict_one(
        center, records, arrivals, F, residual, scale, base, "CANDIDATE"
    )
    check(
        diag["assimilated_records"] == len(records)
        and not diag["duplicate_records"]
        and not diag["retrospective_records"],
        "incorrect assimilation",
    )
    return (live, recon), dict(
        used=diag["assimilated_records"],
        failure_rate=diag["solver_failure_rate"],
        max_kkt=max(t["projected_gradient_inf"] for t in diag["epoch_terms"]),
        residual_max=float(np.max(abs(residual))),
    )


def patch(truth, refs, records, F, noise):

    stations = sorted({r.cell for r in refs})
    # Fixed four-by-four square centred in an interior station gap.
    cells = np.array([i * 32 + j for i in range(14, 18) for j in range(14, 18)])
    check(not set(cells) & set(stations), "station overlap")
    src = np.zeros_like(truth)
    src[336:360, cells] = 4.0
    delta = advance(np.zeros(1024), F, src)
    changed = truth + delta
    check((truth > 0).all(), "linear superposition would violate clipping")
    newrefs = tuple(replace(r, value=float(r.value + delta[r.epoch, r.cell])) for r in refs)
    changed_records = {}
    for name, items in records.items():
        changed_records[name] = tuple(
            replace(
                r,
                value=float(
                    np.clip(changed[r.epoch + 48, r.cell] + eps - 12.0 * r.corrupted, -50, 50)
                ),
            )
            for r, eps in zip(items, noise, strict=True)
        )
    return changed, newrefs, changed_records, src > 0


def load_ap(seed, name, hist):
    arm = H / "jobs" / str(seed) / name / "AP_SHARED_CORE"
    m = read(arm / "prediction_manifest.json")
    row = next(r for r in hist["method_rows"] if r["method"] == "AP_SHARED_CORE")
    check(
        m["selected_hash"] == hist["selected_hash"]
        and m["trace_hash"] == hist["trace_hash"]
        and m["identity"] == row["prediction_identity"],
        "prediction manifest",
    )
    path = Path(os.environ.get("AP_ARCHIVE", str(ROOT))) / arm.relative_to(ROOT) / "prediction.npz"
    if not path.is_file():
        return None
    check(sha(path) == row["prediction_sha256"] == m["prediction_sha256"], "corrupt archive")
    with np.load(path, allow_pickle=False) as data:
        return data["live"], data["reconstructed"]


def records_for(seed):
    meta = read(out / f"{seed}.json")
    path = cache / f"{seed}.npz"
    check(
        sha(path) == meta["cache_sha256"] and meta["lock"] == sha(out / "manifest.json"),
        "selection cache",
    )
    with np.load(path, allow_pickle=False) as data:
        ix, times = data["indices"], data["times"]
    rec = {}
    configs = {}
    for name in reg["worlds"]["cells"]:
        cfg = old._config(reg, name)
        configs[name] = cfg
        w = generate_world(cfg, seed)
        items, arr, h = selected(w, ix, times)
        check(
            h == meta["selected_hash"] == history(seed, name)["selected_hash"], "selection identity"
        )
        rec[name] = items
        if name == "severe_clean":
            truth, refs, weather, mechanism = (
                w.truth,
                w.reference_observations,
                w.public_meteorology,
                w.physical_mechanism,
            )
            arrivals = arr
            # Index-to-noise coupling validates simulator record ordering and clipping.
            noise = rng_streams(seed)["measurement"].normal(
                0.0, cfg["world"]["measurement_sigma"], len(w.observations)
            )[ix]
        else:
            check(
                np.array_equal(w.truth, truth)
                and refs == w.reference_observations
                and arrivals == arr,
                "physical pairing",
            )
        raw = np.array([truth[r.epoch + 48, r.cell] for r in items]) + noise
        raw -= np.array([12.0 * r.corrupted for r in items])
        check(np.array_equal(np.clip(raw, -50, 50), [r.value for r in items]), "measurement replay")
        del w
    return truth, refs, weather, mechanism, rec, arrivals, meta, configs["severe_clean"], noise


def job(spec):
    stage, seed, token = spec
    folder = HERE / "evidence" / stage
    todo = []
    for cond in protocol[stage]:
        p = folder / cond / f"{seed}.json"
        if p.exists():
            r = read(p)
            check(
                r["lock"] == token and r["seed"] == seed and r["condition"] == cond,
                "resume mismatch",
            )
        else:
            todo.append((cond, p))
    if not todo:
        return seed
    truth0, refs0, weather, mech, rec0, arr, meta, cfg, noise = records_for(seed)
    original = backbone(refs0, weather, cfg, seed)
    public_hist = next(
        r for r in history(seed, "severe_clean")["method_rows"] if r["method"] == "PUBLIC"
    )
    check(
        abs(evaluate(truth0, (original[48:], original[48:]))["live"]["rmse"] - public_hist["rmse"])
        < 1e-10,
        "public history mismatch",
    )
    for cond, p in todo:
        start = time.monotonic()
        truth, refs, rec, public, mask = truth0, refs0, rec0, original, None
        detail = {}
        if cond == "estimated":
            F, u, detail = fitted(public[:48])
            init = public[47]
            forward = advance(init, F, u)
        else:
            F = mech.transition
            factor = protocol[stage][cond]
            U = mech.exogenous_forcing
            U = U if factor == 1 else 1.2 + factor * (U - 1.2)
            # Epoch 0 uses the public baseline without access to the initial plume.
            trajectory = advance(np.full(1024, 12.0), F, U[1:678])
            init, forward = trajectory[46], trajectory[47:]
            u = U[48:678]
            if cond == "hidden":
                truth, refs, rec, mask = patch(truth, refs, rec, F, noise)
                public = backbone(refs, weather, cfg, seed)
        check(forward.shape == (630, 1024), "drain")
        center = public[48:]
        a = dict(metrics=evaluate(truth, (forward, forward), mask), used=0, failure_rate=0.0)
        pair, diagnostics = solve(center, public[47], F, u, (), {})
        b = dict(metrics=evaluate(truth, pair, mask), **diagnostics)
        results = {}
        for name, items in rec.items():
            hist = history(seed, name)
            pair = load_ap(seed, name, hist) if stage == "S1" else None
            reuse = pair is not None
            if reuse:
                oldrow = next(r for r in hist["method_rows"] if r["method"] == "AP_SHARED_CORE")
                diagnostics = dict(
                    used=len(items),
                    failure_rate=oldrow["solver_failure_rate"],
                    max_kkt=oldrow["projected_gradient_inf"],
                    archive_sha256=oldrow["prediction_sha256"],
                )
            else:
                pair, diagnostics = solve(center, public[47], F, u, items, arr)
            c = dict(metrics=evaluate(truth, pair, mask), reuse=reuse, **diagnostics)
            if stage == "S1":
                row = next(r for r in hist["method_rows"] if r["method"] == "AP_SHARED_CORE")
                m = c["metrics"]
                check(
                    abs(m["live"]["rmse"] - row["live_rmse"]) < 1e-8
                    and abs(m["reconstructed"]["rmse"] - row["rmse"]) < 1e-8
                    and m["live"]["recall"] == row["event_recall"]
                    and m["live"]["events"] == row["event_support"],
                    "joint mismatch",
                )
            pair, diagnostics = solve(forward, init, F, u, items, arr, True)
            d = dict(metrics=evaluate(truth, pair, mask), **diagnostics)
            results[name] = dict(a=a, b=b, c=c, d=d)
            detail[name] = dict(
                readings=digest(np.array([r.value for r in items])), config_hash=hist["config_hash"]
            )
        save(
            p,
            dict(
                lock=token,
                seed=seed,
                condition=cond,
                world=digest(truth),
                public=digest(public),
                forcing=digest(u),
                transition=digest(F.data),
                arms=results,
                info=detail,
                transport={
                    k: meta[k]
                    for k in (
                        "trace",
                        "selected_hash",
                        "eligible",
                        "timely",
                        "selected",
                        "same_epoch",
                    )
                },
                seconds=time.monotonic() - start,
            ),
        )
        print(seed, cond, "complete", round(time.monotonic() - start), flush=True)
    return seed


if __name__ == "__main__":
    stage = sys.argv[1]
    check(stage in ("S1", "S2"), "stage")
    files = [
        HERE / k for k in ["common.py", "protocol.json", "scoring.py", "joint.py", "replay.py"]
    ] + [
        out / "manifest.json",
        H / "source_lock.json",
        *sorted((ROOT / "airproof").glob("*.py")),
        *sorted((HERE / "restore/joint").rglob("*.py")),
    ]
    token = lock(
        HERE / "evidence" / stage,
        files,
        dict(
            seeds=seeds,
            conditions=protocol[stage],
            scale=scale,
            numpy=np.__version__,
            scipy=scipy.__version__,
            python=platform.python_version(),
        ),
    )
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        print(list(pool.map(job, [(stage, s, token) for s in seeds])))
