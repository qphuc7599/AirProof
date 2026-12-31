"""Content checks and process-local snapshot selection. Run each study in a fresh interpreter."""

from pathlib import Path
import json, sys, hashlib, os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
H = ROOT / "reports/v7/reviewer_revision/shared_resource_core_confirmation_v3"
REG = Path("configs/v7/reviewer_shared_resource_core_confirmation_v3.json")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".partial")
    t.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8")
    t.replace(p)


def activate(mode):
    sys.path.insert(0, str(ROOT))
    import airproof

    patch = HERE / "restore" / mode
    airproof.__path__.insert(0, str(patch / "airproof"))
    if mode == "joint":
        inv = read(H / "source_lock.json")["source_inventory"]
        check(
            sha(H / "source_lock.json") == read(H / "manifest.json")["source_lock_sha256"],
            "source lock",
        )
        sys.path.insert(0, str(patch / "scripts"))
    else:
        m = read(HERE / "stress_history.json")
        inv = {
            **m["source_sha256"],
            "configs/v5/protocol.yaml": m["protocol_sha256"],
            "reports/v4_primary/core_final_7600_7629_20260903/base_configuration.yaml": m[
                "base_sha256"
            ],
        }
    for name, digest in inv.items():
        p = patch / name
        check(sha(p if p.exists() else ROOT / name) == digest, name)
    return inv


def identity(files):
    return {str(p.relative_to(ROOT).as_posix()): sha(p) for p in sorted(files)}


def lock(run, files, extra):
    p = run / "manifest.json"
    obj = dict(files=identity(files), **extra)
    if p.exists():
        check(read(p) == obj, "resume mismatch: use a new run")
    else:
        save(p, obj)
    return sha(p)
