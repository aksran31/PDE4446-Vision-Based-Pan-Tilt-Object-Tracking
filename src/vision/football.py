"""
football.py - Object B detector: small black-and-white football.

Stage 1 (find candidates, colour + shape):
  The ball is a round blob containing BOTH many dark and many white pixels.
  dark mask (low V) + white mask (low S, high V) -> combine -> close gaps
  -> keep round blobs with enough dark AND enough white.
Stage 2 (optional feature check, ORB):
  If models/football_ref.png exists (a cropped photo of the ball), ORB
  keypoints inside each candidate are matched against it. Good matches raise
  the score. It is a bonus only - a poor match never rejects the ball, so a
  change of lighting cannot make the tracker lose it.
Works best against a plain mid-tone background (not black, not white).
"""

import cv2
import numpy as np

from src import config
from src.vision.base import BaseDetector, circularity, contour_to_detection

CLOSE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
OPEN_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
REF_PATH = config.ROOT / "models" / "football_ref.png"


class FootballDetector(BaseDetector):
    label = "football"
    DEFAULTS = {
        "Dark V Max": (70, 255),
        "White S Max": (60, 255),
        "White V Min": (170, 255),
        "Min Area": (1500, 20000),
        "Min Circ %": (55, 100),
        "Min Dark %": (12, 100),
        "Min White %": (12, 100),
    }

    def __init__(self):
        super().__init__()
        self.orb = None
        self.matcher = None
        self.ref_des = None
        self._load_reference()

    def _load_reference(self):
        """Compute ORB descriptors of the reference photo (if there is one)."""
        if not REF_PATH.exists():
            return
        img = cv2.imread(str(REF_PATH), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return
        orb = cv2.ORB_create(500)
        _, des = orb.detectAndCompute(img, None)
        if des is not None and len(des) >= 2:
            self.orb = orb
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
            self.ref_des = des
            print(f"[football] feature check enabled ({len(des)} reference features)")

    def _feature_score(self, frame, bbox):
        """0..1 = how many ORB features in the candidate match the reference."""
        x, y, w, h = bbox
        pad = int(0.2 * max(w, h))
        y0, y1 = max(0, y - pad), min(frame.shape[0], y + h + pad)
        x0, x1 = max(0, x - pad), min(frame.shape[1], x + w + pad)
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        _, des = self.orb.detectAndCompute(gray, None)
        if des is None or len(des) < 2:
            return 0.0
        good = 0
        for pair in self.matcher.knnMatch(des, self.ref_des, k=2):
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good += 1
        return min(1.0, good / 10.0)

    def detect(self, frame):
        p = self.params
        hsv = self.to_hsv(frame)
        _, s, v = cv2.split(hsv)

        dark = ((v <= p["Dark V Max"]).astype(np.uint8)) * 255
        white = (((s <= p["White S Max"]) & (v >= p["White V Min"]))
                 .astype(np.uint8)) * 255

        combined = cv2.bitwise_or(dark, white)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, CLOSE_K)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, OPEN_K)
        self.last_mask = combined

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in contours:
            area = cv2.contourArea(c)
            if area < p["Min Area"]:
                continue
            circ = circularity(c)
            if circ < p["Min Circ %"] / 100.0:
                continue

            filled = np.zeros(combined.shape, np.uint8)
            cv2.drawContours(filled, [c], -1, 255, -1)
            n = max(cv2.countNonZero(filled), 1)
            dark_frac = cv2.countNonZero(cv2.bitwise_and(dark, filled)) / n
            white_frac = cv2.countNonZero(cv2.bitwise_and(white, filled)) / n
            if dark_frac < p["Min Dark %"] / 100.0:
                continue
            if white_frac < p["Min White %"] / 100.0:
                continue

            pattern = min(1.0, 2.0 * min(dark_frac, white_frac))
            if self.ref_des is not None:
                feat = self._feature_score(frame, cv2.boundingRect(c))
                score = 0.4 * circ + 0.3 * pattern + 0.3 * feat
            else:
                score = 0.5 * circ + 0.5 * pattern
            if best is None or score > best[0]:
                best = (score, c)

        if best is None:
            return None
        return contour_to_detection(self.label, best[1], best[0])
