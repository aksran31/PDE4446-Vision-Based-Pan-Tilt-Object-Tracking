"""
tennis_ball.py - Object A detector: orange tennis / ping-pong ball.
"""

import cv2
import numpy as np

from src.vision.base import BaseDetector, circularity, contour_to_detection

OPEN_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
CLOSE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


class TennisBallDetector(BaseDetector):
    label = "tennis_ball"
    DEFAULTS = {
        "Low H": (9, 179), "High H": (42, 179),
        "Low S": (170, 255), "High S": (255, 255),
        "Low V": (199, 255), "High V": (255, 255),
        "Min Area": (1500, 20000),
        "Min Circ %": (60, 100),
    }

    def detect(self, frame):
        p = self.params
        hsv = self.to_hsv(frame)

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

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        min_circ = p["Min Circ %"] / 100.0

        for c in contours:
            area = cv2.contourArea(c)
            if area < p["Min Area"]:
                continue

            circ = circularity(c)
            if circ < min_circ:
                continue

            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            solidity = (area / hull_area) if hull_area > 0 else 0.0
            if solidity < 0.72:
                continue

            (_, _), r = cv2.minEnclosingCircle(c)
            fill = min(1.0, area / (np.pi * r * r + 1e-6))
            score = 0.45 * circ + 0.35 * fill + 0.20 * solidity

            if best is None or score > best[0]:
                best = (score, c)

        if best is None:
            return None
        return contour_to_detection(self.label, best[1], best[0])