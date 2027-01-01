"""Prepare an independent run outside the checkout without copying any measured outcomes."""

from prepare import prepare
from common import HERE
from pathlib import Path
import shutil, sys

if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    prepare(dest)
    base = dest / "citizen_study"
    for rel in (
        "extension/design.json",
        "extension/seed_check.json",
        "extension/confirmation/design.json",
        "event/design.json",
        "event/seed_check.json",
        "event/transport_design.json",
    ):
        target = base / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / rel, target)
