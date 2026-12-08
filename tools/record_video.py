"""
record_video.py - record the webcam to recordings/ so you can replay it later
through the tracker:  python -m src.interface.main --source recordings/xxx.avi

    python tools/record_video.py            (camera 1; press q to stop)
    python tools/record_video.py --camera 0
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}")
        return

    config.RECORDINGS_DIR.mkdir(exist_ok=True)
    path = config.RECORDINGS_DIR / f"rec_{datetime.now():%Y%m%d_%H%M%S}.avi"
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
    print(f"Recording to {path}. Press q to stop.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        cv2.imshow("Recording (q to stop)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
