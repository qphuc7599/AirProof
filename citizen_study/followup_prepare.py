"""Set up another result-free directory from a matching checkout."""

from pathlib import Path
from common import HERE
from prepare import prepare
import shutil
import sys

if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    prepare(dest)
    folder = dest / "citizen_study"
    for rel in (
        "extension/design.json",
        "extension/seed_check.json",
        "extension/confirmation/design.json",
        "event/transport_design.json",
        "event/seed_check.json",
        "followup/transport_design.json",
        "followup/seed_check.json",
        "followup/design.json",
        "entrant/transport_design.json",
        "entrant/seed_check.json",
        "entrant/design.json",
        "guard/design.json",
        "guard/transport_design.json",
        "guard/seed_check.json",
        "negative/design.json",
        "negative/transport_design.json",
        "negative/seed_check.json",
        "adaptive/design.json",
        "adaptive/seed_check.json",
        "adaptive/transport_design.json",
        "adaptive/core/manifest.json",
        "adaptive/transport/manifest.json",
        "adaptive/results/manifest.json",
        "entrant/core/manifest.json",
        "entrant/transport/manifest.json",
        "entrant/results/manifest.json",
        "followup/core/manifest.json",
        "followup/transport/manifest.json",
        "followup/results/manifest.json",
    ):
        target = folder / rel
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(HERE / rel, target)
