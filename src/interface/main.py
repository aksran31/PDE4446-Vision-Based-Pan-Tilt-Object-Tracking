"""
main.py - the complete tracking system (run this one).

Information flow, once per frame:
  camera/video -> ObjectClassifier (3 detectors, picks the object)
      -> raw centre -> KalmanTracker (smooth / bridge gaps / predict ahead)
      -> error from frame centre -> PanTiltServo (PD control, limits)
      -> rig.command() (clamp, slew limit, rate limit, keep-alive) -> Arduino
  every frame is also logged to results/*.csv for evaluation.

Examples (run from the project root):
  python -m src.interface.main                       # webcam 1, mock rig
  python -m src.interface.main --rig serial --port COM5
  python -m src.interface.main --source recordings/test.avi --loop
  python -m src.interface.main --source recordings/test.avi --headless

Keys: 0 auto-identify | 1 tennis ball | 2 football | 3 bow
      x flip pan direction | y flip tilt direction | + / - speed
      k Kalman on/off | space motion on/off | c recentre | t tune window
      r reset detector to defaults | a advanced control window
      f predictive search on/off | h auto-centre when lost on/off | m mask window on/off | l lighting fix on/off | s save settings | q or Esc quit

Tip: if the camera runs AWAY from the object (to the end stop), that axis is
reversed - press x (pan) or y (tilt), then s to remember it. A red warning
appears on screen when this is detected.
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config                                                 # noqa: E402
from src.evaluation.evaluation import (MetricsLogger, format_summary,   # noqa: E402
                                       load_csv, summarise)
from src.hardware.pan_tilt_controller import (MockRig, SerialRig,       # noqa: E402
                                              find_arduino_port,
                                              list_serial_ports)
from src.interface.controls import Controls                            # noqa: E402
from src.interface.mask_panel import MaskWindow                        # noqa: E402
from src.interface.tuner import Tuner                                  # noqa: E402
from src.tracking.kalman_tracker import KalmanTracker                  # noqa: E402
from src.tracking.object_classifier import ObjectClassifier            # noqa: E402
from src.tracking.lost_target import LostTargetBehavior   # noqa: E402
from src.tracking.pid_controller import DirectionWatch, PanTiltServo   # noqa: E402
from src.vision import build_detectors                                 # noqa: E402
from src.vision.base import get_light_normalise, set_light_normalise   # noqa: E402

WIN_MAIN = "Pan-Tilt Tracker"


def parse_args():
    ap = argparse.ArgumentParser(description="Vision-based pan-tilt object tracker")
    ap.add_argument("--source", default=str(config.CAMERA_INDEX),
                    help="camera index (e.g. 1) or path to a video file")
    ap.add_argument("--mode", default="auto",
                    choices=["auto", "tennis_ball", "football", "bow"])
    ap.add_argument("--rig", default="mock", choices=["mock", "serial"])
    ap.add_argument("--port", help="serial port, e.g. COM5 (auto-detected if omitted)")
    ap.add_argument("--list-ports", action="store_true", help="list serial ports and exit")
    ap.add_argument("--no-kalman", action="store_true", help="start with Kalman off")
    ap.add_argument("--no-masks", action="store_true", help="start with mask window off")
    ap.add_argument("--no-search", action="store_true",
                    help="do not sweep in the object's last direction when it is lost")
    ap.add_argument("--no-recentre", action="store_true",
                    help="do not return to centre when the object is lost")
    ap.add_argument("--invert-pan", action="store_true")
    ap.add_argument("--invert-tilt", action="store_true")
    ap.add_argument("--loop", action="store_true", help="loop a video file")
    ap.add_argument("--lock-exposure", action="store_true",
                    help="try to switch off camera auto-exposure / auto-white-balance")
    ap.add_argument("--light-fix", action="store_true",
                    help="start with lighting normalisation ON (toggle with l)")
    ap.add_argument("--headless", action="store_true",
                    help="no windows, run as fast as possible (for testing videos)")
    ap.add_argument("--record", help="save the annotated video to this .avi file")
    ap.add_argument("--log", help="CSV log path (default results/run_<time>.csv)")
    return ap.parse_args()


def open_source(text, lock_exposure=False):
    """Open a camera (digits) or a video file. Returns (cap, is_file, fps)."""
    is_file = not text.isdigit()
    if is_file:
        cap = cv2.VideoCapture(text)
    elif sys.platform == "win32":
        cap = cv2.VideoCapture(int(text), cv2.CAP_DSHOW)   # faster/more reliable on Windows
        if not cap.isOpened():                             # some webcams dislike DSHOW
            cap.release()
            cap = cv2.VideoCapture(int(text), cv2.CAP_ANY)
    else:
        cap = cv2.VideoCapture(int(text))
    if not is_file:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if lock_exposure:
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)               # fixed white balance
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)      # 0.25 = manual (DirectShow)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1:
        fps = 30.0
    return cap, is_file, fps


def make_rig(args):
    """Create the mock or real rig. Returns None if the real one can't be opened."""
    if args.rig == "mock":
        return MockRig()
    port = args.port or find_arduino_port()
    if port is None:
        print("No Arduino found. Plug it in, or give --port COMx (see --list-ports).")
        return None
    try:
        return SerialRig(port)
    except Exception as exc:                      # serial.SerialException etc.
        print(f"Could not open {port}: {exc}")
        return None


def put(frame, text, y, color=(255, 255, 255)):
    """Text with a dark outline so it is readable on any background."""
    cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def draw_overlay(frame, det, raw, est, target, info):
    """Draw detection, frame centre, Kalman estimate and status text."""
    h, w = frame.shape[:2]
    centre = (w // 2, h // 2)
    cv2.drawMarker(frame, centre, (255, 255, 255), cv2.MARKER_CROSS, 40, 1)
    cv2.circle(frame, centre, 40, (255, 255, 255), 1)        # "centred enough" zone

    if det is not None:
        cv2.drawContours(frame, [det.contour], -1, (0, 255, 0), 2)
        x, y, _, _ = det.bbox
        cv2.putText(frame, f"{det.label} {det.score:.2f}", (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    if raw is not None:
        cv2.circle(frame, raw, 5, (0, 0, 255), -1)              # raw centre (red)
    if est is not None:
        cv2.circle(frame, (int(est[0]), int(est[1])), 9, (255, 100, 0), 2)  # Kalman (blue)
    if target is not None:
        cv2.line(frame, centre, (int(target[0]), int(target[1])), (0, 255, 255), 1)

    if info.get("aim") is not None and info["aim"] != centre:
        cv2.drawMarker(frame, info["aim"], (0, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 2)

    state_color = {"TRACKING": (0, 255, 0), "COASTING": (0, 200, 255),
                   "ACQUIRING": (255, 200, 0),
                   "LOST": (0, 0, 255)}.get(info["state"], (255, 255, 255))
    put(frame, f"Object: {info['label'] or '-'}   mode: {info['mode']}", 18)
    put(frame, f"State: {info['state']}", 38, state_color)
    put(frame, f"FPS {info['fps']:.1f}   loop {info['loop_ms']:.1f} ms", 58)
    put(frame, f"Error px: {info['err']}", 78)
    put(frame, f"CMD pan {info['pan']:+.3f}  tilt {info['tilt']:+.3f}", 98, (0, 255, 255))
    put(frame, f"Kalman {'ON' if info['kalman'] else 'OFF'}   "
               f"motion {'ON' if info['motion'] else 'PAUSED'}", 118)
    put(frame, f"Light fix: {'ON' if get_light_normalise() else 'OFF'}   "
               f"Masks: {'ON' if info['masks'] else 'OFF'}   "
               f"Search: {'ON' if info.get('search_on') else 'OFF'}   "
               f"Auto-centre: {'ON' if info.get('recentre_on') else 'OFF'}", 158)
    put(frame, f"Rig: {info['rig']}", 138,
        (0, 0, 255) if "ERROR" in info["rig"] else (255, 255, 255))
    put(frame, info["controls"], 178, (255, 255, 0))
    if info.get("message"):
        put(frame, info["message"], 198, (0, 255, 255))
    if info.get("lost_phase") == "search":
        put(frame, f"Target lost - searching {info.get('search_text', '')}", 218, (0, 165, 255))
    elif info.get("lost_phase") == "recentre":
        put(frame, "Target lost - returning to centre", 218, (0, 165, 255))
    for i, axis in enumerate(info.get("wrong_way", [])):
        key = "X" if axis == "pan" else "Y"
        text = f"{axis.upper()} seems REVERSED (camera runs away) - press {key}"
        y = h - 20 - 30 * i
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)


def main(extra_setup=None):
    """extra_setup(detectors) - optional hook (used by main2.py for its overrides)."""
    args = parse_args()
    if args.list_ports:
        for p in list_serial_ports():
            print(p.device, "-", p.description)
        return 0

    cap, is_file, src_fps = open_source(args.source, args.lock_exposure)
    set_light_normalise(args.light_fix)
    if not cap.isOpened():
        print(f"Cannot open source: {args.source}")
        return 1

    rig = make_rig(args)
    if rig is None:
        cap.release()
        return 1

    detectors = build_detectors()
    if extra_setup is not None:
        extra_setup(detectors)
    classifier = ObjectClassifier(detectors, mode=args.mode)
    kf = KalmanTracker()
    use_kalman = not args.no_kalman
    servo = PanTiltServo()
    watch = DirectionWatch()
    tuner = Tuner()
    mask_win = MaskWindow(enabled=not args.no_masks)

    log_path = args.log or (config.RESULTS_DIR /
                            f"run_{datetime.now():%Y%m%d_%H%M%S}.csv")
    logger = MetricsLogger(log_path)
    writer = None

    gui = not args.headless
    if gui:
        cv2.namedWindow(WIN_MAIN)
    controls = Controls(gui=gui, invert_pan=args.invert_pan, invert_tilt=args.invert_tilt)

    latency = config.LATENCY_S
    message, message_until = "", 0.0
    motion_on = True
    lost = LostTargetBehavior(search=config.AUTO_SEARCH and not args.no_search,
                              recentre=config.AUTO_RECENTRE and not args.no_recentre)
    prev_label = None
    fps_ema = 0.0
    t_start = time.perf_counter()
    t_prev = t_start
    print(f"Running. Logging to {log_path}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_file and args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            t_read = time.perf_counter()
            h, w = frame.shape[:2]

            # time step: real clock for a camera, video frame period for a file
            dt = (1.0 / src_fps) if is_file else max(0.005, min(0.2, t_read - t_prev))
            t_prev = t_read
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst_fps

            if gui:
                controls.read()
                tuner.update()
            latency = controls.apply(servo, kf, rig, w)

            # 1) identify + locate
            label, det = classifier.process(frame)
            if label != prev_label:                   # new object: restart the filters
                kf.reset()
                servo.hold()
                watch.reset()
                lost.reset()
                prev_label = label
                if tuner.is_open:
                    if label:
                        tuner.open(detectors[label])
                    else:
                        tuner.close()
            raw = det.center if det else None

            if gui and mask_win.enabled:
                per_obj = {
                    k: (det if k == label else d.detect(frame))
                    for k, d in detectors.items()
                }
                mask_win.show(detectors, per_obj)

            # 2) filter
            if use_kalman:
                est, state = kf.step(raw, dt)
                target = kf.predict_ahead(latency) if est is not None else None
            else:
                est = None
                target = raw
                state = "TRACKING" if raw is not None else "LOST"

            # 3) control (hold still when there is no target)
            #    aim point = frame centre + trim (for an off-centre camera mount)
            err_px = "-"
            trim_x, trim_y = controls.trim()
            aim = (int(w / 2 + trim_x), int(h / 2 + trim_y))
            tracking = target is not None and motion_on and state == "TRACKING"
            lost_phase = None
            if tracking:                  # drive ONLY on a real detection, never while coasting
                tx = min(max(target[0], 0), w - 1)
                ty = min(max(target[1], 0), h - 1)
                ex_n = (tx - aim[0]) / (w / 2)
                ey_n = (ty - aim[1]) / (h / 2)
                pan, tilt = servo.update(ex_n, ey_n, dt)
                lost.seen(ex_n, ey_n, dt)          # remember where it is heading
            else:
                lost.missing(dt, visible=(state == "TRACKING"))
                if motion_on:
                    # lost: sweep the way it was heading, then drift back to centre
                    pan, tilt, lost_phase = lost.command(servo, dt)
                else:
                    pan, tilt = servo.hold()

            # 4) send safely to the rig, then sync the controller to what was
            #    really sent (anti-wind-up: no overshoot after slew limiting)
            sent_pan, sent_tilt = rig.command(pan, tilt)
            servo.sync(sent_pan, sent_tilt)
            if tracking:
                watch.update(ex_n, ey_n, sent_pan, sent_tilt,
                             rig.limit_pan, rig.limit_tilt, dt)
                if watch.suspicious() and motion_on:   # camera is running away: stop it
                    motion_on = False
                    servo.hold()
                    message = "Direction looks WRONG - motion PAUSED (SPACE to resume)"
                    message_until = time.monotonic() + 5.0
            else:
                watch.pause()
            loop_ms = (time.perf_counter() - t_read) * 1000.0

            # 5) log + display
            ex = (raw[0] - w / 2) if raw else None
            ey = (raw[1] - h / 2) if raw else None
            if raw:
                err_px = f"({ex:+.0f}, {ey:+.0f})"
            logger.log(t=time.perf_counter() - t_start, fps=fps_ema, loop_ms=loop_ms,
                       label=label or "", state=state,
                       raw_x=float(raw[0]) if raw else None,
                       raw_y=float(raw[1]) if raw else None,
                       est_x=est[0] if est else None, est_y=est[1] if est else None,
                       err_x_px=ex, err_y_px=ey, pan_cmd=sent_pan, tilt_cmd=sent_tilt)

            if gui or args.record:
                info = dict(label=label, mode=classifier.mode, state=state, fps=fps_ema,
                            loop_ms=loop_ms, err=err_px, pan=sent_pan, tilt=sent_tilt,
                            kalman=use_kalman, motion=motion_on, masks=mask_win.enabled,
                            rig=rig.status_text(), controls=controls.summary(),
                            aim=aim, wrong_way=watch.suspicious(),
                            recentre_on=lost.recentre_on, search_on=lost.search_on,
                            lost_phase=lost_phase, search_text=lost.search_text(),
                            message=message if time.monotonic() < message_until else "")
                draw_overlay(frame, det, raw, est, target, info)
            if args.record:
                if writer is None:
                    Path(args.record).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"MJPG"),
                                             src_fps, (w, h))
                writer.write(frame)

            if gui:
                cv2.imshow(WIN_MAIN, frame)
                wait = 1
                if is_file:                           # play a video at its own speed
                    wait = max(1, int((1.0 / src_fps - (time.perf_counter() - t_read)) * 1000))
                key = cv2.waitKey(wait) & 0xFF
                msg = controls.handle_key(key) if key != 255 else None
                if msg:
                    message, message_until = msg, time.monotonic() + 2.0
                    if key in (ord("x"), ord("y")):
                        watch.reset()
                    continue
                if key in (ord("q"), 27):
                    break
                elif key == ord("0"):
                    classifier.set_mode("auto")
                elif key == ord("1"):
                    classifier.set_mode("tennis_ball")
                elif key == ord("2"):
                    classifier.set_mode("football")
                elif key == ord("3"):
                    classifier.set_mode("bow")
                elif key == ord("k"):
                    use_kalman = not use_kalman
                    kf.reset()
                elif key == ord(" "):
                    motion_on = not motion_on
                elif key == ord("h"):
                    lost.recentre_on = not lost.recentre_on
                    message = f"Auto-centre when lost: {'ON' if lost.recentre_on else 'OFF'}"
                    message_until = time.monotonic() + 2.0
                elif key == ord("f"):
                    lost.search_on = not lost.search_on
                    message = f"Predictive search when lost: {'ON' if lost.search_on else 'OFF'}"
                    message_until = time.monotonic() + 2.0
                elif key == ord("c"):
                    servo.recentre()
                    watch.reset()
                    lost.reset()
                elif key == ord("t"):
                    if tuner.is_open:
                        tuner.close()
                    elif label:
                        tuner.open(detectors[label])
                elif key == ord("m"):
                    mask_win.toggle()
                elif key == ord("l"):
                    set_light_normalise(not get_light_normalise())
                elif key == ord("r") and label:
                    detectors[label].reset_params()
                    if tuner.is_open:
                        tuner.open(detectors[label])      # refresh its sliders
                    message, message_until = f"{label}: defaults restored", time.monotonic() + 2.0
                elif key == ord("s"):
                    controls.save()
                    if label:
                        detectors[label].save_params()
                    message, message_until = "Settings saved", time.monotonic() + 2.0
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        print("Shutting down: recentring rig...")
        rig.close()
        cap.release()
        if writer:
            writer.release()
        logger.close()
        if gui:
            controls.close()
            mask_win.close()
            cv2.destroyAllWindows()

    rows = load_csv(log_path)
    if rows:
        print(format_summary(summarise(rows)))
        print(f"Log saved: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())