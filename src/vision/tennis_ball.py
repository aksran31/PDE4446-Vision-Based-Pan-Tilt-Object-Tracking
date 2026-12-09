"""
tennis_ball.py - Object A detector: orange tennis / ping-pong ball.

Pipeline:
  1. HSV colour threshold (wide enough for the shadowed side of the ball).
  2. Open/close to remove speckle, then FILL HOLES. The shiny highlight and
     the printed logo on a ping-pong ball are not "orange", so without this
     the mask looks like a crescent / ring and fails the roundness test.
  3. Shape tests on the CONVEX HULL (round outline), plus a fill test
     (how much of the enclosing circle is orange) and solidity.
  4. The centre comes from the enclosing circle, so a ball half in shadow
     is still aimed at its true middle.
"""

import cv2
import numpy as np

from src.vision.base import BaseDetector, Detection, circularity

OPEN_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
CLOSE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

MIN_SOLIDITY = 0.60      # area / hull area (a crescent from a highlight is ~0.6-0.8)
MIN_FILL = 0.45          # area / enclosing-circle area (hand / arm blobs are low)
EDGE_RELAX = 0.25        # a ball cut off by the frame edge is less round: relax the tests


def _fill_holes(mask):
    """Fill every enclosed hole (highlight, logo) inside the white blobs."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return filled, contours


def _circle_contour(cx, cy, r, n=48):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)
    return np.round(pts).astype(np.int32).reshape(-1, 1, 2)


class TennisBallDetector(BaseDetector):
    label = "tennis_ball"
    # Tuned on docs/images (97 labelled orange-ball frames, resized to 640x480):
    # the ball's hue is 14-30, saturation drops to ~110 near the highlight and
    # brightness falls to ~90 on the shadow side. The old defaults (S>=170,
    # V>=199) threw away about half of the ball, so it was rarely found.
    DEFAULTS = {
        "Low H": (5, 179), "High H": (32, 179),
        "Low S": (140, 255), "High S": (255, 255),
        "Low V": (100, 255), "High V": (255, 255),
        "Min Area": (500, 20000),
        "Min Circ %": (70, 100),     # roundness of the hull outline
    }

    def _file(self):
        # New file name: values saved for the OLD detector (e.g. S>=170, V>=199)
        # would otherwise be loaded and silently undo the fix.
        from src import config
        return config.CONFIG_DIR / f"{self.label}_v2.json"

    def detect(self, frame):
        p = self.params
        hsv = self.to_hsv(frame)

        low_h, high_h = sorted((p["Low H"], p["High H"]))
        low_s, high_s = sorted((p["Low S"], p["High S"]))
        low_v, high_v = sorted((p["Low V"], p["High V"]))

        mask = cv2.inRange(hsv, (low_h, low_s, low_v), (high_h, high_s, high_v))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN_K)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_K)
        mask, contours = _fill_holes(mask)
        self.last_mask = mask

        best = None
        h_img, w_img = mask.shape[:2]
        for c in contours:
            area = cv2.contourArea(c)
            if area < p["Min Area"]:
                continue

            # Ball partly outside the picture? That is exactly when the camera
            # must move, so accept a less round shape there.
            x, y, w, h = cv2.boundingRect(c)
            at_edge = x <= 1 or y <= 1 or x + w >= w_img - 1 or y + h >= h_img - 1
            relax = EDGE_RELAX if at_edge else 0.0
            min_circ = p["Min Circ %"] / 100.0 - relax

            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0:
                continue
            solidity = area / hull_area
            if solidity < MIN_SOLIDITY:
                continue

            circ = circularity(hull)
            if circ < min_circ:
                continue

            (cx, cy), r = cv2.minEnclosingCircle(hull)
            fill = min(1.0, area / (np.pi * r * r + 1e-6))
            if fill < MIN_FILL - relax:
                continue

            score = 0.45 * circ + 0.35 * fill + 0.20 * solidity
            if best is None or score > best[0]:
                best = (score, cx, cy, r, area)

        if best is None:
            return None
        score, cx, cy, r, area = best
        outline = _circle_contour(cx, cy, r)
        return Detection(self.label, (int(round(cx)), int(round(cy))), outline,
                         cv2.boundingRect(outline), float(area), float(score))
