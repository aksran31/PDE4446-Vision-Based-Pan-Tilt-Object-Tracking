"""
eval_dataset.py - test current detectors against dataset images.
Supports docs/images/<split>/images (with labels in docs/images/<split>/labels)
and flat docs/images (with labels in docs/labels).
"""

import argparse
import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vision import build_detectors  # noqa: E402

PREFIX_TO_LABEL = {
    "orange_ball": "tennis_ball",
    "tennis_ball": "tennis_ball",
    "football": "football",
    "bow_clip": "bow",
    "bow": "bow",
}


def infer_expected_label(filename: str) -> str | None:
    low = filename.lower()
    for prefix, label in PREFIX_TO_LABEL.items():
        if prefix in low:
            return label
    return None


def resolve_image_dir(split: str | None) -> Path | None:
    if split:
        split_dir = ROOT / "docs" / "images" / split / "images"
        if split_dir.exists():
            return split_dir
    flat_dir = ROOT / "docs" / "images"
    if flat_dir.exists():
        return flat_dir
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None, help="optional subfolder under docs/images")
    ap.add_argument("--limit", type=int, default=200, help="max images to check")
    
    args = ap.parse_args()

    img_dir = resolve_image_dir(args.split)
    if img_dir is None:
        print(f"Folder not found: {ROOT / 'docs' / 'images' / args.split / 'images'} or {ROOT / 'docs' / 'images'}")
        return 1

    images = sorted(
        p for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )[: args.limit]

    detectors = build_detectors()
    stats = {
        k: {"expected": 0, "matched": 0, "false_pos": 0}
        for k in ("tennis_ball", "football", "bow")
    }

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        expected = infer_expected_label(img_path.name)
        if expected in stats:
            stats[expected]["expected"] += 1

        for name, det_obj in detectors.items():
            det = det_obj.detect(frame)
            if det is not None:
                if name == expected:
                    stats[name]["matched"] += 1
                else:
                    stats[name]["false_pos"] += 1

    for name, s in stats.items():
        exp = s["expected"]
        hit = s["matched"]
        rate = (hit / exp * 100.0) if exp else 0.0
        print(f"{name:12s} | matched: {hit:3d}/{exp:3d} ({rate:5.1f}%) | false_pos: {s['false_pos']:3d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())