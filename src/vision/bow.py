"""
bow.py - Object C detector: purple polka-dot bow hair clip.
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

        low_h = min(p["Low H"], p["High H"])
        high_h = max(p["Low H"], p["High H"])
        low_s = min(p["Low S"], p["High S"])
        high_s = max(p["Low S"], p["High S"])
        low_v = min(p["Low V"], p["High V"])
        high_v = max(p["Low V"], p["High V"])

        mask = cv2.inRange(hsv, (low_h, low_s, low_v), (high_h, high_s, high_v))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN_K)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_K)
        self.last_mask = mask

        white = ((s <= p["White S Max"]) & (v >= p["White V Min"])).astype(np.uint8)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        min_dots = p["Min Dots %"] / 100.0

        for c in contours:
            area = cv2.contourArea(c)
            if area < p["Min Area"]:
                continue

            x, y, w, h = cv2.boundingRect(c)
            if w <= 0 or h <= 0:
                continue

            local_cnt = c.copy()
            local_cnt[:, :, 0] -= x
            local_cnt[:, :, 1] -= y

            filled = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(filled, [local_cnt], -1, 1, -1)
            n = max(int(np.count_nonzero(filled)), 1)

            dots_frac = float(np.count_nonzero(white[y:y + h, x:x + w] & filled)) / n
            if dots_frac < min_dots:
                continue

            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            solidity = (area / hull_area) if hull_area > 0 else 0.0
            score = 0.5 * min(1.0, dots_frac / 0.08) + 0.5 * solidity

            if best is None or score > best[0]:
                best = (score, hull)

        if best is None:
            return None
        return contour_to_detection(self.label, best[1], best[0])