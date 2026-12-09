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
MAX_SLEW_PER_S = 2.0          # max change of pan/tilt per second (units/s)
SEND_RATE_HZ = 40.0           # max commands per second
KEEPALIVE_S = 0.5             # resend the same command at least this often
MAX_PENDING_ACKS = 4          # stop sending if this many "OK" are outstanding

# Direction calibration: set to -1.0 if the rig moves the wrong way.
# (Find out with tools/calibrate_rig.py, or use --invert-pan / --invert-tilt)
PAN_SIGN = -1.0
TILT_SIGN = -1.0

# ---------- Control ----------
KP = 0.8
MAX_SLEW_PER_S = 1.0
LATENCY_S = 0.0     # raise again once tracking is stable
KD = 0.0
DEADBAND = 0.03     # normalised error (0.03 ~ 10 px on a 640 px wide frame)

# ---------- Kalman filter ----------
KF_ACCEL_SIGMA = 600.0   # px/s^2, how hard the object can accelerate
KF_MEAS_SIGMA = 3.0      # px, detection noise
KF_MAX_MISSES = 10       # frames we coast on the prediction before LOST
KF_GATE_PX = 200.0       # reject detections further than this from prediction
KF_MAX_REJECTS = 10      # ...unless this many in a row (then re-initialise)
                         # (was 5: a steady false blob stole the track in 0.17 s)
KF_CONFIRM_FRAMES = 3    # detections in a row needed before a new track starts
