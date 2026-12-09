"""
base.py - shared types and helpers for all object detectors.

Every detector (tennisball.py, football.py, bow.py) inherits BaseDetector
and returns a Detection (or None) from detect(frame).
Tunable numbers live in self.params so the UI can show trackbars for them
and save/load them as JSON in the config/ folder.
"""

import json
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src import config


# Lighting normalisation (toggle with the 'l' key). When ON, brightness is
# evened out (CLAHE on the L channel) before colour thresholding, which helps
# in poor / uneven light. Re-tune the HSV sliders after switching it.
LIGHT_NORMALISE = False
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def set_light_normalise(enabled: bool):
    global LIGHT_NORMALISE
    LIGHT_NORMALISE = bool(enabled)


def get_light_normalise() -> bool:
    return LIGHT_NORMALISE


@dataclass
class Detection:
    """One detected object in one frame."""
    label: str                      # e.g. "tennis_ball"
    center: Tuple[int, int]         # (x, y) in pixels
    contour: np.ndarray             # outline, for drawing
    bbox: Tuple[int, int, int, int] # x, y, w, h
    area: float                     # contour area in pixels^2
    score: float                    # 0..1 confidence (used for auto-ID)


def contour_to_detection(label, contour, score) -> Optional[Detection]:
    """Build a Detection from a contour (centre from image moments)."""
    m = cv2.moments(contour)
    if m["m00"] == 0:
        return None
    cx = int(m["m10"] / m["m00"])
    cy = int(m["m01"] / m["m00"])
    return Detection(label, (cx, cy), contour, cv2.boundingRect(contour),
                     float(cv2.contourArea(contour)), float(score))


def circularity(contour) -> float:
    """1.0 = perfect circle, lower = less round."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0.0
    return float(min(1.0, 4.0 * np.pi * area / (perimeter * perimeter)))


class BaseDetector:
    """Parent class for the three detectors."""

    label = "object"
    # name -> (default value, trackbar maximum)
    DEFAULTS = {}

    def __init__(self):
        self.params = {k: v[0] for k, v in self.DEFAULTS.items()}
        self.last_mask = None        # shown in the tuning window
        self.load_params()

    # ---- saving / loading tuned values ----
    def _file(self):
        return config.CONFIG_DIR / f"{self.label}.json"

    def load_params(self):
        try:
            data = json.loads(self._file().read_text())
        except (OSError, ValueError):
            return
        for key in self.params:
            if key in data:
                self.params[key] = int(data[key])

    def reset_params(self):
        """Back to the built-in defaults (key r). Press s afterwards to keep them."""
        self.params = {k: v[0] for k, v in self.DEFAULTS.items()}

    def save_params(self):
        config.CONFIG_DIR.mkdir(exist_ok=True)
        self._file().write_text(json.dumps(self.params, indent=2))
        print(f"Saved {self._file()}")

    # ---- to be implemented by each detector ----
    def detect(self, frame) -> Optional[Detection]:
        raise NotImplementedError

    @staticmethod
    def to_hsv(frame):
        """(Optional lighting fix), blur to reduce noise, then BGR -> HSV."""
        if LIGHT_NORMALISE:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
            frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        return cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
