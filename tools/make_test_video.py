"""
make_test_video.py - makes a synthetic video (orange ball moving, with noise
and a short disappearance) so the whole pipeline can be tested with no camera.

    python tools/make_test_video.py                 -> recordings/synthetic_ball.avi
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

W, H, FPS, SECONDS = 640, 480, 30, 20


def main():
    out_path = config.RECORDINGS_DIR / "synthetic_ball.avi"
    out_path.parent.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    rng = np.random.default_rng(1)
    for i in range(FPS * SECONDS):
        t = i / FPS
        frame = np.full((H, W, 3), (120, 140, 90), np.uint8)       # plain background
        x = int(320 + 200 * math.sin(0.7 * t))
        y = int(240 + 120 * math.sin(1.1 * t + 1.0))
        if not (8.0 < t < 8.5):                                    # ball disappears briefly
            cv2.circle(frame, (x, y), 40, (30, 160, 255), -1)       # orange (BGR)
        noise = rng.normal(0, 6, frame.shape)
        frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
