"""
lost_target.py - what the rig does when the object disappears.

Two behaviours, in order:

1. PREDICTIVE SEARCH. If the object was heading out of view (it was near the
   edge of the frame, or moving quickly towards it) when it vanished, the camera
   keeps sweeping the same way for a short time (SEARCH_TIME_S) to try to catch
   up with it. This covers the case where the ball is pulled away faster than
   the camera can follow.
2. RE-CENTRE. If the object is still not found, wait a moment, then ease the
   camera back to the centre position at a gentle speed.

The search reuses PanTiltServo.update() with a made-up "the object is over
there" error, so it automatically obeys the calibrated PAN_SIGN / TILT_SIGN,
gains and limits - no direction logic is duplicated here.

The class only decides WHAT to command; main.py decides WHEN to call it
(never while motion is paused) and sends the result through the safe rig layer.
"""

from src import config


class LostTargetBehavior:
    """Remembers where the object was heading and drives the search / return home."""

    def __init__(self, search=config.AUTO_SEARCH, recentre=config.AUTO_RECENTRE):
        self.search_on = search
        self.recentre_on = recentre
        self.reset()

    def reset(self):
        self.lost_time = 0.0          # seconds since the object was last really tracked
        self.last_err = None          # last normalised error (x, y) while tracked
        self.err_vel = (0.0, 0.0)     # smoothed error velocity (per second)
        self.search_dir = (0, 0)      # -1/0/+1 per axis: where to look; image axes (x right, y down)

    # ---- called every frame --------------------------------------------------
    def seen(self, ex_n, ey_n, dt):
        """Object tracked this frame. ex_n/ey_n: normalised offset from the aim point."""
        self.lost_time = 0.0
        if self.last_err is not None:
            vx = (ex_n - self.last_err[0]) / dt
            vy = (ey_n - self.last_err[1]) / dt
            self.err_vel = (0.6 * self.err_vel[0] + 0.4 * vx,     # low-pass: detections are noisy
                            0.6 * self.err_vel[1] + 0.4 * vy)
        self.last_err = (ex_n, ey_n)
        # Where will it be shortly? Last position pushed along its velocity.
        lead = (ex_n + config.SEARCH_LEAD_S * self.err_vel[0],
                ey_n + config.SEARCH_LEAD_S * self.err_vel[1])
        # Only search along an axis where it was clearly heading off-screen.
        self.search_dir = tuple(
            (1 if v > 0 else -1) if abs(v) >= config.SEARCH_TRIGGER else 0 for v in lead)

    def missing(self, dt, visible=False):
        """Object NOT tracked this frame (visible=True means it is, but motion is paused)."""
        if visible:
            self.lost_time = 0.0
            return
        self.lost_time += dt
        self.last_err = None            # a gap makes velocity estimates meaningless
        self.err_vel = (0.0, 0.0)       # (search_dir is kept: that is the whole point)

    # ---- decide what to do -----------------------------------------------------
    @property
    def has_direction(self):
        return self.search_dir != (0, 0)

    def phase(self):
        """'search', 'recentre' or None (just hold still) for the current lost time."""
        t = self.lost_time
        search_end = config.SEARCH_DELAY_S + config.SEARCH_TIME_S
        if self.search_on and self.has_direction:
            if config.SEARCH_DELAY_S <= t < search_end:
                return "search"
            home_after = config.RECENTRE_AFTER_S + config.SEARCH_TIME_S   # let the search finish first
        else:
            home_after = config.RECENTRE_AFTER_S
        if self.recentre_on and t >= home_after:
            return "recentre"
        return None

    def command(self, servo, dt):
        """Next (pan, tilt, phase). phase None means hold still (no new motion)."""
        phase = self.phase()
        if phase == "search":
            pan, tilt = servo.update(self.search_dir[0] * config.SEARCH_ERR,
                                     self.search_dir[1] * config.SEARCH_ERR, dt)
        elif phase == "recentre":
            pan, tilt = servo.step_to_centre(dt, config.RECENTRE_SPEED)
        else:
            pan, tilt = servo.hold()
        return pan, tilt, phase

    def search_text(self):
        """Human-readable search direction for the overlay (as the camera sees it)."""
        words = []
        if self.search_dir[1]:
            words.append("down" if self.search_dir[1] > 0 else "up")
        if self.search_dir[0]:
            words.append("right" if self.search_dir[0] > 0 else "left")
        return " ".join(words)
