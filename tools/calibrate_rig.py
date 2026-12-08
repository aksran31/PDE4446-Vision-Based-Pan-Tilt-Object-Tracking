"""
calibrate_rig.py - find out which way the rig moves (do this ONCE on the real rig).

    python tools/calibrate_rig.py --port COM5

It sends small, slow test moves and asks you to watch the camera:
  * when PAN is POSITIVE, does the camera turn to the RIGHT or the LEFT (as seen from behind it)?
  * when TILT is POSITIVE, does the camera look UP or DOWN?
Correct directions for tracking:  object right of centre -> camera must turn right,
object below centre -> camera must tilt down.
If a direction is wrong, run the tracker with --invert-pan and/or --invert-tilt
(or set PAN_SIGN / TILT_SIGN in src/config.py).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.hardware.pan_tilt_controller import SerialRig, find_arduino_port  # noqa: E402


def hold(rig, pan, tilt, seconds):
    """Keep commanding a position for a while (the rig glides there safely)."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rig.command(pan, tilt)
        time.sleep(0.025)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    args = ap.parse_args()
    port = args.port or find_arduino_port()
    if not port:
        print("Arduino not found. Use --port COMx")
        return

    rig = SerialRig(port)
    try:
        print("Centre"); hold(rig, 0, 0, 2)
        print("PAN +0.3  -> watch which way the camera turns"); hold(rig, 0.3, 0, 3)
        print("Centre"); hold(rig, 0, 0, 2)
        print("PAN -0.3"); hold(rig, -0.3, 0, 3)
        print("Centre"); hold(rig, 0, 0, 2)
        print("TILT +0.3 -> watch up or down"); hold(rig, 0, 0.3, 3)
        print("Centre"); hold(rig, 0, 0, 2)
        print("TILT -0.3"); hold(rig, 0, -0.3, 3)
        print("Centre"); hold(rig, 0, 0, 2)
        print("\nIf POSITIVE pan turned LEFT  -> use --invert-pan")
        print("If POSITIVE tilt looked UP   -> use --invert-tilt")
        print("(for tracking: object right of centre must turn the camera right; "
              "object below centre must tilt the camera down)")
    finally:
        rig.close()


if __name__ == "__main__":
    main()
