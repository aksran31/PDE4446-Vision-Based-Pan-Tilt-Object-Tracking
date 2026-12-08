"""
mask_panel.py - side-by-side mask reference window for tennis_ball, football, and bow.
"""

from typing import Dict, Optional
import cv2
import numpy as np

from src.vision.base import BaseDetector, Detection

WIN_MASKS = "Detection Masks"
ORDER = ("tennis_ball", "football", "bow")
TITLES = {
    "tennis_ball": "1: Tennis Ball",
    "football": "2: Football",
    "bow": "3: Bow Clip",
}


def _make_tile(
    detector: Optional[BaseDetector],
    det: Optional[Detection],
    title: str,
    tile_w: int = 240,
    tile_h: int = 180,
) -> np.ndarray:
    if detector is not None and getattr(detector, "last_mask", None) is not None:
        m = detector.last_mask
        if m.ndim == 3:
            m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
        if m.dtype != np.uint8:
            m = np.clip(m, 0, 255).astype(np.uint8)
        if m.max() == 1:
            m = m * 255
        vis = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    else:
        vis = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)

    vis = cv2.resize(vis, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)

    if det is not None:
        status = f"DETECTED ({det.score:.2f})"
        color = (0, 255, 0)
    else:
        status = "NOT DETECTED"
        color = (0, 80, 255)

    cv2.rectangle(vis, (0, 0), (tile_w - 1, tile_h - 1), color, 2)
    cv2.rectangle(vis, (0, 0), (tile_w, 22), (20, 20, 20), -1)
    cv2.putText(vis, title, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    cv2.rectangle(vis, (0, tile_h - 24), (tile_w, tile_h), (20, 20, 20), -1)
    cv2.putText(vis, status, (6, tile_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
    return vis


class MaskWindow:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._open = False

    def toggle(self):
        self.enabled = not self.enabled
        if not self.enabled:
            self.close()

    def show(
        self,
        detectors: Dict[str, BaseDetector],
        per_object_dets: Dict[str, Optional[Detection]],
    ):
        if not self.enabled:
            return
        if not self._open:
            cv2.namedWindow(WIN_MASKS, cv2.WINDOW_AUTOSIZE)
            self._open = True
        tiles = [
            _make_tile(detectors.get(k), per_object_dets.get(k), TITLES[k])
            for k in ORDER
        ]
        cv2.imshow(WIN_MASKS, np.hstack(tiles))

    def close(self):
        if self._open:
            try:
                cv2.destroyWindow(WIN_MASKS)
            except cv2.error:
                pass
            self._open = False