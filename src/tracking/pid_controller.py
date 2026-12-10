"""
pid_controller.py - turns pixel error into pan/tilt commands.

The firmware wants an ABSOLUTE position (-1..+1), not a speed. We therefore
use a velocity-form controller:

    velocity = Kp*error + Ki*integral(error) + Kd*d(error)/dt   (units/second)
    command  = command + velocity*dt                            (then clamped)

The camera is on the servos, so moving the servos reduces the image error:
the error goes to zero and the command stops changing = object centred.
A small soft dead-band stops the rig twitching when the error is tiny.
"""

import math

from src import config

I_LIMIT = 0.5   # anti-windup limit on the integral term


def clamp(value, low, high):
    return max(low, min(high, value))


class AxisPID:
    """PID for one axis (pan or tilt). Error is normalised to -1..+1."""

    def __init__(self, kp, ki, kd, deadband):
        self.kp, self.ki, self.kd, self.deadband = kp, ki, kd, deadband
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev = None
        self.d_filt = 0.0

    def update(self, err, dt):
        dt = max(dt, 1e-3)
        # soft dead-band: ignore the first `deadband` of error, no sudden jump
        e = math.copysign(max(0.0, abs(err) - self.deadband), err)
        self.integral = clamp(self.integral + e * dt, -I_LIMIT, I_LIMIT)
        d = 0.0 if self.prev is None else (e - self.prev) / dt
        self.prev = e
        self.d_filt = 0.6 * self.d_filt + 0.4 * d       # low-pass the derivative
        return self.kp * e + self.ki * self.integral + self.kd * self.d_filt


class PanTiltServo:
    """Holds the current pan/tilt command and updates it from the image error."""

    def __init__(self, kp=config.KP, ki=config.KI, kd=config.KD,
                 deadband=config.DEADBAND,
                 limit_pan=config.PAN_LIMIT, limit_tilt=config.TILT_LIMIT,
                 sign_pan=config.PAN_SIGN, sign_tilt=config.TILT_SIGN):
        self.pid_x = AxisPID(kp, ki, kd, deadband)
        self.pid_y = AxisPID(kp, ki, kd, deadband)
        self.limit_pan, self.limit_tilt = limit_pan, limit_tilt
        self.sign_pan, self.sign_tilt = sign_pan, sign_tilt
        self.pan = 0.0
        self.tilt = 0.0

    def set_gains(self, kp, ki, kd, deadband):
        for pid in (self.pid_x, self.pid_y):
            pid.kp, pid.ki, pid.kd, pid.deadband = kp, ki, kd, deadband

    def update(self, err_x, err_y, dt):
        """err_x/err_y: object offset from frame centre, -1..+1. Returns (pan, tilt)."""
        vx = self.pid_x.update(err_x, dt)
        vy = self.pid_y.update(err_y, dt)
        self.pan = clamp(self.pan + self.sign_pan * vx * dt,
                         -self.limit_pan, self.limit_pan)
        self.tilt = clamp(self.tilt + self.sign_tilt * vy * dt,
                          -self.limit_tilt, self.limit_tilt)
        return self.pan, self.tilt

    def hold(self):
        """Object not available: keep the camera where it is."""
        self.pid_x.reset()
        self.pid_y.reset()
        return self.pan, self.tilt

    def step_to_centre(self, dt, speed):
        """Move the command one small step towards (0, 0); never overshoots.

        Used when the object has been lost for a while: the camera drifts back
        to the home position at `speed` units/second instead of snapping there.
        Returns the new (pan, tilt).
        """
        self.pid_x.reset()
        self.pid_y.reset()
        step = max(0.0, speed) * dt
        self.pan = self.pan - math.copysign(min(abs(self.pan), step), self.pan)
        self.tilt = self.tilt - math.copysign(min(abs(self.tilt), step), self.tilt)
        return self.pan, self.tilt

    def recentre(self):
        self.pan = 0.0
        self.tilt = 0.0
        self.hold()

    def sync(self, pan, tilt):
        """Anti-wind-up: start the next step from what the rig REALLY sent.

        The rig slew-limits (and sometimes skips) commands. Without this the
        internal command kept running ahead of the camera and then overshot.
        """
        self.pan, self.tilt = pan, tilt


class DirectionWatch:
    """Spots a pan or tilt axis that is wired / calibrated the wrong way round.

    When an axis is reversed the camera turns AWAY from the object, so the
    error keeps growing while the command keeps moving - until it slams into
    the end stop. This watches for exactly that and raises a flag (the UI shows
    a warning: press X / Y to flip that axis). It only warns, never flips.
    """

    WARN_AFTER_S = 0.8

    def __init__(self):
        self.reset()

    def reset(self):
        self.bad_time = {"pan": 0.0, "tilt": 0.0}
        self.prev = None

    def update(self, err_x, err_y, pan, tilt, limit_pan, limit_tilt, dt):
        """Call once per frame while TRACKING with motion on."""
        if self.prev is not None:
            pex, pey, ppan, ptilt = self.prev
            for axis, e, pe, c, pc, lim in (("pan", err_x, pex, pan, ppan, limit_pan),
                                            ("tilt", err_y, pey, tilt, ptilt, limit_tilt)):
                moving = abs(c - pc) > 1e-4
                error_growing = abs(e) > 0.25 and abs(e) > abs(pe) + 0.002
                stuck_at_end = abs(c) >= lim - 1e-3 and abs(e) > 0.5
                if (moving and error_growing) or stuck_at_end:
                    self.bad_time[axis] += dt
                else:
                    self.bad_time[axis] = max(0.0, self.bad_time[axis] - 2 * dt)
        self.prev = (err_x, err_y, pan, tilt)

    def pause(self):
        """No target this frame: forget the previous sample."""
        self.prev = None

    def suspicious(self):
        """List of axes ("pan"/"tilt") that look reversed."""
        return [a for a, t in self.bad_time.items() if t >= self.WARN_AFTER_S]
