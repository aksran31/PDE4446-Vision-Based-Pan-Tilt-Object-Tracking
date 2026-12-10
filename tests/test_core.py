"""Basic automated tests. Run from the project root:  python -m pytest"""

import cv2
import numpy as np

from src.hardware.pan_tilt_controller import MockRig
from src.tracking.kalman_tracker import KalmanTracker
from src.tracking.object_classifier import ObjectClassifier
from src.tracking.pid_controller import PanTiltServo
from src.vision import build_detectors


def orange_frame():
    frame = np.full((480, 640, 3), (120, 140, 90), np.uint8)
    cv2.circle(frame, (400, 200), 45, (30, 160, 255), -1)
    return frame


def test_tennis_ball_detected_at_right_place():
    det = build_detectors()["tennis_ball"].detect(orange_frame())
    assert det is not None
    assert abs(det.center[0] - 400) < 4 and abs(det.center[1] - 200) < 4


def test_plain_background_gives_no_detection():
    frame = np.full((480, 640, 3), (120, 140, 90), np.uint8)
    for d in build_detectors().values():
        assert d.detect(frame) is None


def test_auto_identification_picks_tennis_ball():
    clf = ObjectClassifier(build_detectors(), mode="auto")
    label, det = clf.process(orange_frame())
    assert label == "tennis_ball" and det is not None


def test_kalman_follows_and_bridges_gaps():
    kf = KalmanTracker(max_misses=5)
    dt = 1 / 30
    for i in range(30):
        pos, state = kf.step((100 + 3 * i, 200), dt)
    assert state == "TRACKING" and abs(pos[0] - 187) < 5
    states = [kf.step(None, dt)[1] for _ in range(7)]
    assert states[:5] == ["COASTING"] * 5 and states[5] == "LOST"


def test_kalman_rejects_false_detection():
    kf = KalmanTracker(gate_px=100)
    for _ in range(10):
        kf.step((300, 200), 1 / 30)
    pos, _ = kf.step((600, 50), 1 / 30)       # wild jump
    assert abs(pos[0] - 300) < 20


def test_servo_deadband_clamp_and_hold():
    # signs fixed to +1 so this test does not depend on the rig calibration in config.py
    servo = PanTiltServo(kp=1.0, ki=0.0, kd=0.0, deadband=0.05, sign_pan=1.0, sign_tilt=1.0)
    assert servo.update(0.01, 0.0, 0.03) == (0.0, 0.0)       # inside dead-band
    for _ in range(1000):
        servo.update(1.0, -1.0, 0.03)
    assert servo.pan == servo.limit_pan and servo.tilt == -servo.limit_tilt
    assert servo.hold() == (servo.pan, servo.tilt)


def test_rig_limits_and_rate():
    rig = MockRig()
    pan, tilt = rig.command(5.0, -5.0)
    assert abs(pan) <= rig.limit_pan and abs(tilt) <= rig.limit_tilt
    assert abs(pan) <= rig.max_slew * 0.2 + 1e-9               # slew-limited
    rig.command(1.0, 1.0)                                      # too soon: not sent
    assert rig.sent == 1


def test_calibrated_signs_push_camera_toward_object():
    """Object right of / below centre must move the command so the camera follows.

    Rig calibration: +pan turns the camera LEFT and +tilt looks UP, so with the
    calibrated signs (-1, -1) an object right/below centre gives NEGATIVE pan/tilt.
    """
    from src import config
    servo = PanTiltServo(kp=1.0, ki=0.0, kd=0.0, deadband=0.0,
                         sign_pan=config.PAN_SIGN, sign_tilt=config.TILT_SIGN)
    pan, tilt = servo.update(0.5, 0.5, 0.05)     # object right and below centre
    assert pan < 0 and tilt < 0


def test_step_to_centre_returns_home_without_overshoot():
    """Lost-target behaviour: the command drifts to (0, 0) and stops exactly there."""
    servo = PanTiltServo(sign_pan=1.0, sign_tilt=1.0)
    servo.pan, servo.tilt = 0.5, -0.3
    last = (servo.pan, servo.tilt)
    for _ in range(200):
        pan, tilt = servo.step_to_centre(0.04, 0.4)
        assert abs(pan) <= abs(last[0]) and abs(tilt) <= abs(last[1])   # always moves towards 0
        assert pan * last[0] >= 0 and tilt * last[1] >= 0               # never crosses 0
        last = (pan, tilt)
    assert (servo.pan, servo.tilt) == (0.0, 0.0)
