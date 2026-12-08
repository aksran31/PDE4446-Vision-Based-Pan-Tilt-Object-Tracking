"""
tuner.py - trackbar window for tuning one detector's parameters live.

Each detector exposes `params` (name -> value) and `DEFAULTS` (name ->
(default, max)). Tuner creates one trackbar per parameter and shows the
detector's mask in the same window.
"""

import cv2
import numpy as np


def _noop(_):
    pass


class Tuner:
    def __init__(self):
        self.detector = None
        self.window = None

    @property
    def is_open(self):
        return self.window is not None

    def open(self, detector):
        self.close()
        self.detector = detector
        self.window = f"Tune: {detector.label}"
        cv2.namedWindow(self.window)
        for name, (_, maximum) in detector.DEFAULTS.items():
            cv2.createTrackbar(name, self.window, detector.params[name], maximum, _noop)

    def update(self):
        """Copy trackbar positions into the detector and show its mask."""
        if not self.is_open:
            return
        if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
            self.window = None            # user closed the window
            return
        for name in self.detector.DEFAULTS:
            pos = cv2.getTrackbarPos(name, self.window)
            if pos >= 0:
                self.detector.params[name] = pos
        mask = self.detector.last_mask
        cv2.imshow(self.window, mask if mask is not None else np.zeros((120, 320), np.uint8))

    def close(self):
        if self.window is not None:
            try:
                cv2.destroyWindow(self.window)
            except cv2.error:
                pass
        self.window = None
        self.detector = None
