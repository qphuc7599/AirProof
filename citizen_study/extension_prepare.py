"""Materialize a clean extension replicate, keeping published evidence immutable."""

from prepare import prepare
from common import HERE
from pathlib import Path
import sys, shutil

if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    prepare(dest)
    base = dest / "citizen_study"
    for name in ("S1", "S2"):
        shutil.copytree(HERE / "evidence" / name, base / "evidence" / name)
    for name in (
        "design.json",
        "seed_check.json",
        "confirmation/design.json",
        "confirmation/seed_check.json",
    ):
        target = base / "extension" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / "extension" / name, target)
