"""
detector_test.py - test and tune ONE detector on its own (no rig, no tracking).

    python tools/detector_test.py --object tennis_ball
    python tools/detector_test.py --object football
    python tools/detector_test.py --object bow --source recordings/x.avi

Move the trackbars until the mask is clean and only the right object is
outlined. Keys: s = save tuned values to config/<object>.json,
r = save the detected object as models/<object>_ref.png (football: this
turns on the ORB feature check), q / Esc = quit.
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config                      # noqa: E402
from src.interface.tuner import Tuner       # noqa: E402
from src.vision import build_detectors      # noqa: E402
from src.vision.base import get_light_normalise, set_light_normalise  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True, choices=["tennis_ball", "football", "bow"])
    ap.add_argument("--source", default=str(config.CAMERA_INDEX))
    args = ap.parse_args()

    detector = build_detectors()[args.object]
    src = int(args.source) if args.source.isdigit() else args.source
    if isinstance(src, int) and sys.platform == "win32":
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        print("Cannot open source")
        return

    tuner = Tuner()
    tuner.open(detector)
    print("Keys: s save values | r save reference photo | q quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        clean = frame.copy()
        tuner.update()
        det = detector.detect(frame)
        if det:
            cv2.drawContours(frame, [det.contour], -1, (0, 255, 0), 2)
            cv2.circle(frame, det.center, 5, (0, 0, 255), -1)
            cv2.putText(frame, f"{det.label} score {det.score:.2f} {det.center}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "not detected", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow(f"Detector test: {args.object}", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            detector.save_params()
        if key == ord("l"):
            set_light_normalise(not get_light_normalise())
            print("Lighting fix:", "ON" if get_light_normalise() else "OFF")
        if key == ord("r") and det:
            x, y, w, h = det.bbox
            out = config.ROOT / "models" / f"{args.object}_ref.png"
            out.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(out), clean[y:y + h, x:x + w])
            print(f"Saved {out}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
