"""
tennis_ball.py - Object A detector: orange tennis / ping-pong ball.

Method (from the lecturer's colour tracker, tidied up):
  blur -> HSV -> inRange (orange) -> open/close -> contours
  -> keep round blobs (circularity check) -> pick the best one.
Default HSV values are the ones tuned on the real ball.
"""

import cv2
import numpy as np

from src.vision.base import BaseDetector, circularity, contour_to_detection

KERNEL = np.ones((5, 5), np.uint8)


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
        mask = cv2.inRange(hsv, (p["Low H"], p["Low S"], p["Low V"]),
                           (p["High H"], p["High S"], p["High V"]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)    # remove specks
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)   # fill holes
        self.last_mask = mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in contours:
            area = cv2.contourArea(c)
            if area < p["Min Area"]:
                continue
            circ = circularity(c)
            if circ < p["Min Circ %"] / 100.0:      # reject non-round orange
                continue
            (_, _), r = cv2.minEnclosingCircle(c)
            fill = area / (np.pi * r * r + 1e-6)    # how well it fills its circle
            score = 0.5 * circ + 0.5 * min(1.0, fill)
            if best is None or score > best[0]:
                best = (score, c)

        if best is None:
            return None
        return contour_to_detection(self.label, best[1], best[0])
