"""
config.py - central settings for the whole project.

Everything you might want to change (camera, serial, limits, control gains)
lives here so the other modules contain no "magic numbers".
"""

from pathlib import Path

# ---------- Folders ----------
ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
LOG_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "results"
RECORDINGS_DIR = ROOT / "recordings"

# ---------- Camera ----------
CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---------- Serial / rig ----------
SERIAL_BAUD = 115200
SERIAL_BOOT_DELAY_S = 2.0     # Arduino resets when the port opens
PAN_LIMIT = 0.9               # software limit (firmware range is +-1.0)
TILT_LIMIT = 0.9
MAX_SLEW_PER_S = 1.0          # max change of pan/tilt per second (units/s)
SEND_RATE_HZ = 40.0           # max commands per second
KEEPALIVE_S = 0.5             # resend the same command at least this often
MAX_PENDING_ACKS = 4          # stop sending if this many "OK" are outstanding

# Direction calibration (measured with tools/serial_test.py on the real rig,
# camera POV): positive pan turned the camera LEFT and positive tilt looked UP,
# the opposite of what tracking needs, so both axes are flipped here.
# Set the signs ONLY here (don't also use the x/y keys or --invert-* flags).
PAN_SIGN = -1.0
TILT_SIGN = -1.0

# ---------- Control ----------
KP = 0.8            # command units/second per unit of normalised error (gentle: safe first live test)
KI = 0.0
KD = 0.0
DEADBAND = 0.03     # normalised error (0.03 ~ 10 px on a 640 px wide frame)
LATENCY_S = 0.0     # how far ahead the Kalman filter predicts; raise once stable

# ---------- Lost-target behaviour ----------
# If the object has not been seen for RECENTRE_AFTER_S seconds, ease the camera
# back to the centre (0, 0) at RECENTRE_SPEED command-units per second, so the
# rig is looking straight ahead and ready to find the object again.
AUTO_RECENTRE = True
RECENTRE_AFTER_S = 2.0      # wait this long after losing the object (ignores brief dropouts)
RECENTRE_SPEED = 0.4        # units/second, gentle (the rig's own slew limit is higher)

# ---------- Kalman filter ----------
KF_ACCEL_SIGMA = 600.0   # px/s^2, how hard the object can accelerate
KF_MEAS_SIGMA = 3.0      # px, detection noise
KF_MAX_MISSES = 10       # frames we coast on the prediction before LOST
KF_GATE_PX = 200.0       # reject detections further than this from prediction
KF_MAX_REJECTS = 10      # ...unless this many in a row (then re-initialise)
                         # (was 5: a steady false blob stole the track in 0.17 s)
KF_CONFIRM_FRAMES = 3    # detections in a row needed before a new track starts
