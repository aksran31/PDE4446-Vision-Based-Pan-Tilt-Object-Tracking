"""
kalman_tracker.py - constant-velocity Kalman filter for the object's pixel position.

State = [x, y, vx, vy]. Measurement = detected centre [x, y].
What it gives the system:
  * smoothing   - noisy centres become a smooth path (less jitter in the servos)
  * bridging    - when detection fails for a few frames it keeps predicting
                  (status COASTING), then gives up (LOST)
  * latency     - predict_ahead() extrapolates forward to compensate for the
                  camera/serial/servo delay
  * gating      - a detection far from the prediction is treated as a false
                  detection and ignored (unless it keeps repeating)
  * confirmation- a NEW track only starts after `confirm_frames` detections in
                  a row at roughly the same place (status ACQUIRING until
                  then), so a one-frame false detection never moves the camera
"""

import numpy as np

from src import config


class KalmanTracker:
    def __init__(self, accel_sigma=config.KF_ACCEL_SIGMA,
                 meas_sigma=config.KF_MEAS_SIGMA,
                 max_misses=config.KF_MAX_MISSES,
                 gate_px=config.KF_GATE_PX,
                 max_rejects=config.KF_MAX_REJECTS,
                 confirm_frames=config.KF_CONFIRM_FRAMES):
        self.accel_sigma = accel_sigma    # process noise (how manoeuvrable)
        self.meas_sigma = meas_sigma      # measurement noise (detector jitter)
        self.max_misses = max_misses
        self.gate_px = gate_px
        self.max_rejects = max_rejects
        self.confirm_frames = max(1, int(confirm_frames))
        self.reset()

    def reset(self):
        """Forget the track (called when the object changes or is lost)."""
        self.x = None
        self.P = None
        self.misses = 0
        self.rejects = 0
        self._cand = None          # candidate position while ACQUIRING
        self._cand_count = 0

    # ---- internal maths ----
    def _init(self, z):
        r = self.meas_sigma ** 2
        self.x = np.array([[z[0]], [z[1]], [0.0], [0.0]], dtype=float)
        self.P = np.diag([r, r, 400.0 ** 2, 400.0 ** 2])
        self.misses = 0
        self.rejects = 0

    def _predict(self, dt):
        F = np.eye(4)
        F[0, 2] = dt
        F[1, 3] = dt
        q = self.accel_sigma ** 2
        Q = q * np.array([
            [dt**4 / 4, 0, dt**3 / 2, 0],
            [0, dt**4 / 4, 0, dt**3 / 2],
            [dt**3 / 2, 0, dt**2, 0],
            [0, dt**3 / 2, 0, dt**2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def _update(self, z):
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.eye(2) * self.meas_sigma ** 2
        y = np.array([[z[0]], [z[1]]]) - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P

    # ---- public API ----
    @property
    def active(self):
        return self.x is not None

    def position(self):
        return (float(self.x[0, 0]), float(self.x[1, 0]))

    def velocity(self):
        return (float(self.x[2, 0]), float(self.x[3, 0]))

    def predict_ahead(self, seconds):
        """Position extrapolated `seconds` into the future (latency compensation)."""
        px, py = self.position()
        vx, vy = self.velocity()
        return (px + vx * seconds, py + vy * seconds)

    def step(self, meas, dt):
        """
        One filter step. meas = (x, y) or None (no detection this frame).
        Returns (position or None, status) with status in
        "TRACKING", "COASTING", "LOST".
        """
        dt = max(dt, 1e-3)
        if self.x is None:
            if meas is None:
                self._cand, self._cand_count = None, 0
                return None, "LOST"
            near = (self._cand is not None and
                    np.hypot(meas[0] - self._cand[0], meas[1] - self._cand[1])
                    <= self.gate_px / 2)
            self._cand_count = self._cand_count + 1 if near else 1
            self._cand = meas
            if self._cand_count < self.confirm_frames:
                return None, "ACQUIRING"            # not sure yet: don't move
            self._init(meas)
            return self.position(), "TRACKING"

        self._predict(dt)

        if meas is not None:
            dist = np.hypot(meas[0] - self.x[0, 0], meas[1] - self.x[1, 0])
            if dist > self.gate_px:                 # suspicious jump
                self.rejects += 1
                if self.rejects > self.max_rejects:  # it keeps happening: believe it
                    self._init(meas)
                    return self.position(), "TRACKING"
                meas = None
            else:
                self.rejects = 0

        if meas is not None:
            self._update(meas)
            self.misses = 0
            return self.position(), "TRACKING"

        self.misses += 1
        if self.misses > self.max_misses:
            self.reset()
            return None, "LOST"
        return self.position(), "COASTING"
