"""
main2.py - same tracker as main.py, plus the dataset-tuned bow-clip overrides.

It used to be a full copy of main.py; now it just reuses main.py so the two
can't drift apart (all control / direction / detection fixes apply here too).

Examples (run from the project root):
  python -m src.interface.main2                       # webcam 1, mock rig
  python -m src.interface.main2 --rig serial --port COM5
  python -m src.interface.main2 --source recordings/test.avi --loop

Keys: see main.py (x / y flip pan / tilt, + / - speed, a advanced, ...).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from src.interface import main as tracker   # noqa: E402


def apply_tuned_overrides(detectors):
    """Dataset-tuned parameter adjustments (bow: 34 % -> 96 % found on docs/images).

    The old football and tennis-ball overrides were removed: the football ones
    only repeated the old defaults (and put back the too-strict brightness
    limit), and the tennis-ball ones (Min Circ 45 %) are too loose for the new
    hull-based roundness test and let hands / skin through.
    """
    if "bow" in detectors:
        detectors["bow"].params.update({
            "White V Min": 135,
            "White S Max": 95,
            "Min Dots %": 0,
            "Min Area": 500,
        })


if __name__ == "__main__":
    sys.exit(tracker.main(extra_setup=apply_tuned_overrides))
