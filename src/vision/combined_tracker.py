from pathlib import Path
import sys
import time
import cv2
import numpy as np

# Ensure project root is on sys.path even when run directly as a script
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vision.bow_clip import PurpleBowDetector
from src.vision.football import FootballDetector
from src.vision.tennis_ball import OrangeBallDetector

try:
    import serial
except ImportError:
    serial = None

CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Set True only when connected to Arduino running PanTiltSerial at 115200 baud
ENABLE_SERIAL = False
SERIAL_PORT = "COM3"
SERIAL_BAUD = 115200

# Safe control & slew-rate limits (in [-1.0, 1.0] servo range)
KP_PAN = 0.50
KP_TILT = 0.50
DEADBAND_PX = 18
MAX_STEP_PER_SEC = 0.85
REFRESH_INTERVAL = 0.04


class SmoothPositionKalman:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32
        )
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 5e-3
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 3.0
        self.initialized = False
        self.missed_frames = 0

    def _set_dt(self, dt: float):
        dt = max(1e-3, min(dt, 0.2))
        self.kf.transitionMatrix = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )

    def reset(self):
        self.initialized = False
        self.missed_frames = 0

    def update(self, cx: int | None, cy: int | None, dt: float, max_coast_frames: int = 10):
        self._set_dt(dt)

        if cx is not None and cy is not None:
            meas = np.array([[np.float32(cx)], [np.float32(cy)]], dtype=np.float32)
            if not self.initialized:
                self.kf.statePost = np.array(
                    [[np.float32(cx)], [np.float32(cy)], [0.0], [0.0]],
                    dtype=np.float32,
                )
                self.kf.statePre = self.kf.statePost.copy()
                self.initialized = True
            else:
                self.kf.correct(meas)
            pred = self.kf.predict()
            self.missed_frames = 0
            return (
                True,
                int(np.clip(pred[0, 0], 0, FRAME_WIDTH - 1)),
                int(np.clip(pred[1, 0], 0, FRAME_HEIGHT - 1)),
            )

        if self.initialized and self.missed_frames < max_coast_frames:
            pred = self.kf.predict()
            self.missed_frames += 1
            return (
                True,
                int(np.clip(pred[0, 0], 0, FRAME_WIDTH - 1)),
                int(np.clip(pred[1, 0], 0, FRAME_HEIGHT - 1)),
            )

        self.reset()
        return False, None, None


class SafePanTiltController:
    def __init__(self, enabled: bool = False, port: str = SERIAL_PORT, baud: int = SERIAL_BAUD):
        self.enabled = enabled
        self.ser = None
        self.pan = 0.0
        self.tilt = 0.0
        self.last_send_time = 0.0

        if self.enabled and serial is not None:
            self.ser = serial.Serial(port, baud, timeout=0.05)
            time.sleep(2.0)

    @staticmethod
    def _clamp(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
        return max(lo, min(hi, val))

    def step_toward_target(self, cx: int | None, cy: int | None, frame_w: int, frame_h: int, dt: float):
        if cx is None or cy is None:
            target_pan, target_tilt = self.pan, self.tilt
        else:
            err_x = (cx - frame_w / 2.0) / (frame_w / 2.0)
            err_y = (cy - frame_h / 2.0) / (frame_h / 2.0)

            if abs(cx - frame_w / 2.0) < DEADBAND_PX:
                err_x = 0.0
            if abs(cy - frame_h / 2.0) < DEADBAND_PX:
                err_y = 0.0

            target_pan = self._clamp(self.pan + KP_PAN * err_x * dt * 5.0)
            target_tilt = self._clamp(self.tilt - KP_TILT * err_y * dt * 5.0)

        max_delta = MAX_STEP_PER_SEC * max(1e-3, dt)
        self.pan = self._clamp(self.pan + self._clamp(target_pan - self.pan, -max_delta, max_delta))
        self.tilt = self._clamp(self.tilt + self._clamp(target_tilt - self.tilt, -max_delta, max_delta))

        now = time.monotonic()
        if self.enabled and self.ser is not None and (now - self.last_send_time) >= REFRESH_INTERVAL:
            cmd = f"{self.pan:.3f} {self.tilt:.3f}\n".encode("ascii")
            self.ser.write(cmd)
            _ = self.ser.readline()
            self.last_send_time = now

        return self.pan, self.tilt

    def close(self):
        if self.ser is not None and self.ser.is_open:
            self.ser.write(b"0.000 0.000\n")
            _ = self.ser.readline()
            self.ser.close()


def select_best_detection(orange_res, football_res, bow_res):
    candidates = []

    o_found, o_cx, o_cy, o_bbox, o_cnt, _, _ = orange_res
    if o_found:
        candidates.append(("Orange Ball", o_cx, o_cy, o_bbox, (0, 255, 0), o_cnt, None))

    f_found, f_cx, f_cy, f_bbox, f_outline, _, _ = football_res
    if f_found:
        candidates.append(("Football", f_cx, f_cy, f_bbox, (255, 165, 0), None, f_outline))

    b_found, b_cx, b_cy, b_bbox, b_cnt, _, _ = bow_res
    if b_found:
        candidates.append(("Bow Clip", b_cx, b_cy, b_bbox, (255, 0, 255), b_cnt, None))

    if not candidates:
        return None

    return max(candidates, key=lambda item: item[3][2] * item[3][3])


def main():
   
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {CAMERA_INDEX}.")
        return

    orange_det = OrangeBallDetector(smooth_alpha=0.35)
    football_det = FootballDetector(smooth_alpha=0.35)
    bow_det = PurpleBowDetector(smooth_alpha=0.35)
    kalman = SmoothPositionKalman()
    rig = SafePanTiltController(enabled=ENABLE_SERIAL)

    prev_time = time.monotonic()
    active_label = None

    print("Combined 3-Object Tracker running. Press 'q' to quit.")

    try:
        while True:
            now = time.monotonic()
            dt = max(1e-3, now - prev_time)
            prev_time = now

            ret, frame = cap.read()
            if not ret:
                print("Error: Cannot read camera frame.")
                break

            h_frame, w_frame = frame.shape[:2]
            center_x, center_y = w_frame // 2, h_frame // 2

            orange_res = orange_det.detect(frame)
            football_res = football_det.detect(frame)
            bow_res = bow_det.detect(frame)

            chosen = select_best_detection(orange_res, football_res, bow_res)

            if chosen is not None:
                label, raw_cx, raw_cy, bbox, color, smooth_cnt, outline = chosen
                if active_label is not None and active_label != label:
                    kalman.reset()
                active_label = label
                tracked, fx, fy = kalman.update(raw_cx, raw_cy, dt)

                x, y, w, h = bbox
                if outline is not None:
                    ox, oy, orad = outline
                    cv2.circle(frame, (ox, oy), orad, color, 2)
                elif smooth_cnt is not None:
                    cv2.drawContours(frame, [smooth_cnt], -1, color, 2)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.circle(frame, (raw_cx, raw_cy), 4, (0, 0, 255), -1)
                cv2.circle(frame, (fx, fy), 7, (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"{label} | Filter: ({fx}, {fy})",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
                pan_cmd, tilt_cmd = rig.step_toward_target(fx, fy, w_frame, h_frame, dt)
            else:
                tracked, fx, fy = kalman.update(None, None, dt)
                if tracked:
                    cv2.circle(frame, (fx, fy), 7, (0, 255, 255), 2)
                    cv2.putText(
                        frame,
                        f"{active_label or 'Target'} (Coasting)",
                        (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )
                    pan_cmd, tilt_cmd = rig.step_toward_target(fx, fy, w_frame, h_frame, dt)
                else:
                    active_label = None
                    pan_cmd, tilt_cmd = rig.step_toward_target(None, None, w_frame, h_frame, dt)

            fps = 1.0 / dt
            cv2.drawMarker(frame, (center_x, center_y), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Pan: {pan_cmd:+.2f} Tilt: {tilt_cmd:+.2f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Combined Pan-Tilt Vision Tracker", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        rig.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()