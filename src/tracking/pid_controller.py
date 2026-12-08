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

    def recentre(self):
        self.pan = 0.0
        self.tilt = 0.0
        self.hold()
