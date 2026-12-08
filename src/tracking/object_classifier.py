"""
object_classifier.py - automatic identification of WHICH object is in view.

Each detector reports a Detection with a 0..1 score. In AUTO mode all three
detectors run on every frame and the best score wins. To avoid flicker
between labels, a different object must win for `switch_frames` frames in a
row (and beat the current one by `margin`) before the label switches.
If several objects are visible, the highest-scoring one is tracked.
Fixed modes ("tennis_ball", "football", "bow") run only that detector.
"""


class ObjectClassifier:
    def __init__(self, detectors, mode="auto", switch_frames=5, margin=0.1):
        self.detectors = detectors
        self.switch_frames = switch_frames
        self.margin = margin
        self.current = None
        self._cand = None
        self._cand_count = 0
        self.mode = "auto"
        self.set_mode(mode)

    def set_mode(self, mode):
        if mode != "auto" and mode not in self.detectors:
            raise ValueError(f"unknown mode {mode}")
        self.mode = mode
        self.current = None if mode == "auto" else mode
        self._cand, self._cand_count = None, 0

    def process(self, frame):
        """Returns (label or None, Detection or None)."""
        if self.mode != "auto":
            self.current = self.mode
            return self.current, self.detectors[self.mode].detect(frame)

        found = {}
        for name, det in self.detectors.items():
            result = det.detect(frame)
            if result is not None:
                found[name] = result
        if not found:
            self._cand, self._cand_count = None, 0
            return self.current, None

        best = max(found, key=lambda n: found[n].score)
        if self.current is None:
            self.current = best
            return self.current, found[best]
        if best == self.current:
            self._cand, self._cand_count = None, 0
            return self.current, found[best]
        if (self.current in found and
                found[best].score < found[self.current].score + self.margin):
            self._cand, self._cand_count = None, 0
            return self.current, found[self.current]

        # a different object is winning: switch only if it keeps winning
        if self._cand == best:
            self._cand_count += 1
        else:
            self._cand, self._cand_count = best, 1
        if self._cand_count >= self.switch_frames:
            self.current = best
            self._cand, self._cand_count = None, 0
            return self.current, found[best]
        return self.current, found.get(self.current)
