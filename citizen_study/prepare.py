"""Keep a separate output root on a clean clone. Never resume into checked-in evidence."""

from pathlib import Path
from common import HERE, ROOT, check
import shutil, sys


def prepare(dest):
    dest = Path(dest).resolve()
    check(
        not dest.exists() and not dest.is_relative_to(ROOT),
        "use a new directory outside the repository",
    )
    dest.mkdir(parents=True)
    for sub in ["airproof", "configs"]:
        shutil.copytree(ROOT / sub, dest / sub, ignore=shutil.ignore_patterns("__pycache__"))
    for rel in [
        "reports/v7/reviewer_revision/shared_resource_core_confirmation_v3",
        "reports/v5/stress_export",
    ]:
        shutil.copytree(ROOT / rel, dest / rel, ignore=shutil.ignore_patterns("*.npz"))
    for rel in [
        "reports/v4_primary/core_final_7600_7629_20260903/base_configuration.yaml",
        "reports/v6/lifetime_budget7_validation_v2/inputs/global_calibration.json",
        "scripts/benchmark_v5_stress.py",
    ]:
        (dest / rel).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / rel, dest / rel)
    shutil.copytree(
        HERE,
        dest / "citizen_study",
        ignore=shutil.ignore_patterns("evidence", "extension", "followup", "entrant", "adaptive", "negative", "guard", "event", "event_descriptive", "__pycache__", ".pytest_cache", ".ruff_cache"),
    )
    print(dest / "citizen_study")


if __name__ == "__main__":
    prepare(sys.argv[1])
