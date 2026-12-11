"""
eval_dataset.py - measure the three detectors on the labelled image set.

The images (docs/images) and their YOLO-format label files (docs/labels) are used
ONLY to tune and evaluate the classical OpenCV detectors - no model is trained.

For every image the expected object is taken from the file name
(orange_ball_*, football_*, bow_clip_*). We then report, per object:

  detected     - the matching detector returned a detection
  correct      - ...and its centre lies INSIDE the labelled bounding box
                 (a detection somewhere else does not count)
  other fired  - how often a DIFFERENT detector also fired on the image
                 (a rough false-positive / confusion measure)
  ms/image     - mean detector run time (real-time budget check)

Usage (from the project root):
    python tools/eval_dataset.py                 # all images, main.py defaults
    python tools/eval_dataset.py --main2         # with the main2.py bow overrides
    python tools/eval_dataset.py --limit 100     # quick check on the first 100 images
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vision import build_detectors  # noqa: E402

IMAGE_DIR = ROOT / "docs" / "images"
LABEL_DIR = ROOT / "docs" / "labels"

# file-name prefix -> detector label
PREFIX_TO_LABEL = {
    "orange_ball": "tennis_ball",
    "tennis_ball": "tennis_ball",
    "football": "football",
    "bow_clip": "bow",
    "bow": "bow",
}


def infer_expected_label(filename):
    """Which object is in this image? (from its file name)"""
    low = filename.lower()
    for prefix, label in PREFIX_TO_LABEL.items():
        if prefix in low:
            return label
    return None


def load_boxes(image_path, width, height):
    """YOLO label file -> list of (x1, y1, x2, y2) boxes in pixels."""
    label_path = LABEL_DIR / (image_path.stem + ".txt")
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, cx, cy, bw, bh = (float(v) for v in parts[:5])
        boxes.append(((cx - bw / 2) * width, (cy - bh / 2) * height,
                      (cx + bw / 2) * width, (cy + bh / 2) * height))
    return boxes


def centre_in_any_box(centre, boxes):
    x, y = centre
    return any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in boxes)


def main():
    ap = argparse.ArgumentParser(description="Evaluate the detectors on the labelled image set.")
    ap.add_argument("--limit", type=int, default=0, help="max images to check (0 = all)")
    ap.add_argument("--main2", action="store_true",
                    help="apply the dataset-tuned overrides that main2.py uses")
    args = ap.parse_args()

    if not IMAGE_DIR.is_dir():
        print(f"Image folder not found: {IMAGE_DIR}")
        return 1

    images = sorted(p for p in IMAGE_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if args.limit:
        images = images[:args.limit]

    detectors = build_detectors()
    if args.main2:
        from src.interface.main2 import apply_tuned_overrides
        apply_tuned_overrides(detectors)

    stats = {k: {"images": 0, "detected": 0, "correct": 0, "other": 0, "ms": 0.0}
             for k in ("tennis_ball", "football", "bow")}

    for path in images:
        expected = infer_expected_label(path.name)
        frame = cv2.imread(str(path))
        if frame is None or expected not in stats:
            continue
        height, width = frame.shape[:2]
        boxes = load_boxes(path, width, height)
        stats[expected]["images"] += 1

        for name, detector in detectors.items():
            start = time.perf_counter()
            detection = detector.detect(frame)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if name == expected:
                stats[name]["ms"] += elapsed_ms
            if detection is None:
                continue
            if name == expected:
                stats[name]["detected"] += 1
                if centre_in_any_box(detection.center, boxes):
                    stats[name]["correct"] += 1
            else:
                stats[expected]["other"] += 1

    print(f"{'object':12s} {'images':>6s} {'detected':>16s} {'correct (in box)':>18s} "
          f"{'other fired':>11s} {'ms/image':>9s}")
    for name, s in stats.items():
        n = s["images"]
        if not n:
            continue
        print(f"{name:12s} {n:6d} {s['detected']:6d} ({100 * s['detected'] / n:5.1f}%) "
              f"{s['correct']:8d} ({100 * s['correct'] / n:5.1f}%) "
              f"{s['other']:11d} {s['ms'] / n:9.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
