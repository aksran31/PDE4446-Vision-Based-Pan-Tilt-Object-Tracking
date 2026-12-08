"""
bow.py - Object C detector: purple polka-dot bow hair clip (not spherical).

Idea:
  1. purple colour mask (HSV) finds the fabric.
  2. the outline is replaced by its CONVEX HULL: the bow's folds and the
     narrow middle make the raw outline change a lot as it rotates, the hull
     is much more stable, so the centre does not jump.
  3. identity check: a plain purple object has no white dots. We count white
     pixels inside the outline; a polka-dot bow has a few percent.
"""

import cv2
import numpy as np

from src.vision.base import BaseDetector, contour_to_detection

OPEN_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
CLOSE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


class BowDetector(BaseDetector):
    label = "bow"
    DEFAULTS = {
        "Low H": (125, 179), "High H": (160, 179),
        "Low S": (60, 255), "High S": (255, 255),
        "Low V": (40, 255), "High V": (255, 255),
        "Min Area": (1200, 30000),
        "White S Max": (70, 255), "White V Min": (170, 255),
        "Min Dots %": (2, 50),
    }

    def detect(self, frame):
        p = self.params
        hsv = self.to_hsv(frame)
        _, s, v = cv2.split(hsv)

        mask = cv2.inRange(hsv, (p["Low H"], p["Low S"], p["Low V"]),
                           (p["High H"], p["High S"], p["High V"]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN_K)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_K)
        self.last_mask = mask

        white = (((s <= p["White S Max"]) & (v >= p["White V Min"]))
                 .astype(np.uint8)) * 255

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in contours:
            area = cv2.contourArea(c)
            if area < p["Min Area"]:
                continue

            filled = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(filled, [c], -1, 255, -1)
            n = max(cv2.countNonZero(filled), 1)
            dots_frac = cv2.countNonZero(cv2.bitwise_and(white, filled)) / n
            if dots_frac < p["Min Dots %"] / 100.0:
                continue                      # purple, but no white dots

            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0.0
            score = 0.5 * min(1.0, dots_frac / 0.08) + 0.5 * solidity
            if best is None or score > best[0]:
                best = (score, hull)

        if best is None:
            return None
        return contour_to_detection(self.label, best[1], best[0])
