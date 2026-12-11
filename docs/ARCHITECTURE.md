# Architecture and design notes

This document expands §3 of the README: what each module does, what flows between modules each frame, and why
the main design decisions were made. Every constant quoted here lives in `src/config.py`.

## 1. One frame, end to end

`src/interface/main.py` runs one loop. For every frame:

1. **Capture** – read a frame from the camera index or video file (`--source`), 640 × 480.
2. **Identify and detect** – `ObjectClassifier.process(frame)` returns `(label, Detection | None)`.
   In fixed modes only that object's detector runs; in *auto* mode all three run and the best score wins
   (with a 5-frame switching hysteresis).
3. **Filter** – `KalmanTracker.step((x, y) | None, dt)` returns `(estimate | None, state)` with state one of
   `ACQUIRING`, `TRACKING`, `COASTING`, `LOST`.
4. **Target point** – `target = kf.predict_ahead(latency)` (latency 0 by default), compared with the aim point
   (frame centre plus optional trim) and normalised by half the frame size: `ex_n, ey_n ∈ [-1, +1]`.
5. **Decide** – if the state is `TRACKING` and motion is on → `PanTiltServo.update(ex_n, ey_n, dt)` and the
   `LostTargetBehavior` remembers where the object is heading. Otherwise → `LostTargetBehavior.command(...)`,
   which holds still, sweeps in the object's last direction, or eases back to centre.
6. **Safety and send** – `rig.command(pan, tilt)` clamps, slew-limits, rate-limits and sends (serial) or just logs (mock).
7. **Direction watchdog** – `DirectionWatch.update(...)` pauses motion if an axis appears to run away.
8. **Display and log** – overlay drawn; one CSV row written (`results/run_*.csv`).

## 2. Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `config.py` | every tunable constant | – |
| `vision/base.py` | `Detection`, `BaseDetector` (HSV, parameter save/load, reset), `circularity` | OpenCV |
| `vision/tennis_ball.py`, `football.py`, `bow.py` | one detector per object | `base` |
| `tracking/object_classifier.py` | which object is in view (auto) or fixed mode | detectors |
| `tracking/kalman_tracker.py` | smoothing, gap bridging, gating, confirmation, look-ahead | NumPy |
| `tracking/pid_controller.py` | `AxisPID`, `PanTiltServo` (two axes), `DirectionWatch` | config |
| `tracking/lost_target.py` | predictive search and return-to-centre | `PanTiltServo` |
| `hardware/pan_tilt_controller.py` | `BaseRig` safety layer, `MockRig`, `SerialRig` | pyserial (real rig only) |
| `interface/main.py` | the loop, overlay, key handling, CLI | all of the above |
| `interface/main2.py` | `main.py` plus dataset-tuned detector overrides | `main` |
| `interface/controls.py`, `tuner.py`, `mask_panel.py` | OpenCV UI windows | OpenCV |
| `evaluation/evaluation.py` | CSV logger, summary statistics, plots | NumPy, matplotlib |

Modules depend downward only (detection → tracking → hardware); the rig layer knows nothing about vision,
which is why a `MockRig` can stand in for the hardware without any other change.

## 3. Kalman filter

State `x = [x, y, vx, vy]ᵀ`, measurement `z = [x, y]ᵀ` (detected centre).

- Transition: `x' = F x`, with `F = I` plus `dt` coupling position to velocity (constant velocity).
- Process noise `Q` is the standard discrete white-noise-acceleration form scaled by `KF_ACCEL_SIGMA² = 600²`
  px/s² – the object is allowed to accelerate sharply because it is moved by hand.
- Measurement noise `R = KF_MEAS_SIGMA² · I`, with `KF_MEAS_SIGMA = 3 px`.
- **Gating:** a measurement further than `KF_GATE_PX = 200 px` from the prediction is ignored; more than
  `KF_MAX_REJECTS = 10` in a row re-initialises the track (the object really did jump).
- **Coasting:** with no usable measurement the filter predicts only, up to `KF_MAX_MISSES = 10` frames, then `LOST`.
- **Confirmation:** a new track needs `KF_CONFIRM_FRAMES = 3` consecutive detections within 100 px of each other.
- **Latency compensation:** `predict_ahead(s) = position + velocity · s`. Disabled by default (see below).

*Why latency compensation is off by default:* the camera is mounted on the servos, so the filter's velocity
estimate in image coordinates includes the camera's own motion as it follows the object. Predicting ahead on that
velocity is therefore only approximately the object's true motion; it is exposed as `LATENCY_S` and the
*Latency ms* slider, to be raised gradually on the rig.

## 4. Controller

Velocity-form PD (Ki and Kd are available but 0 by default) per axis:

```
e  = normalised pixel error, with a soft dead-band of DEADBAND (0.03) removed
v  = Kp·e + Ki·∫e + Kd·de/dt          (units/s; integral clamped to ±0.5; derivative low-pass filtered)
c  = clamp(c + sign·v·dt, ±0.9)
```

**Why velocity form:** the firmware takes an absolute position, but the error being corrected is relative to the
camera's current direction. Integrating a velocity command gives smooth motion that stops by itself when the error
reaches zero, and it cannot jump to a new absolute position the way a pure proportional-to-position law would.

**Why the sign matters:** with a wrong sign the loop has *positive* feedback – the camera turns away from the object,
the error grows, and the command runs to the end stop. Direction was measured on the rig (positive pan = camera
left, positive tilt = camera up) and encoded as `PAN_SIGN = TILT_SIGN = −1`; `DirectionWatch` is the safety net.

**Loop-gain estimate (design reasoning, not a measurement):** with a typical ~60° horizontal field of view and
85° of servo travel per command unit, one command unit moves the image by roughly 2.8 half-frames. `KP = 0.8`
therefore gives a closed-loop time constant of about 0.45 s, which leaves a comfortable margin against the
camera, USB and servo delay; the earlier default `KP = 1.5` had a faster (0.24 s) and less forgiving response.

## 5. Serial safety layer

`BaseRig.command()` is the **single** path to the hardware:

1. clamp to ±0.9;
2. skip the send if the previous one was < 25 ms ago (40 Hz cap);
3. skip if nothing changed by more than 0.002 and the last send was < 0.5 s ago (but re-send at 0.5 s: the firmware
   detaches idle servos, and re-sending re-attaches them);
4. slew-limit the step to `1.0 · min(elapsed, 0.2 s)`;
5. `SerialRig._write` polls the `OK` replies, refuses to send while 4 commands are unacknowledged, and formats
   `"%.3f %.3f\n"`.
Serial exceptions are caught and surfaced as `RIG ERROR`; shutdown glides the rig back to 0, 0.

## 6. Lost-target behaviour (`lost_target.py`)

```
TRACKING ──object vanishes──► hold still (0.1 s, ignores dropouts)
   ▲                              │ it was heading off-screen?
   │ re-acquired                  ├─ yes ► SEARCH: sweep that way ≤ 1.5 s ──► hold ──► RE-CENTRE after 2 s more
   └──────────────────────────────┴─ no  ► hold still ─────────────────────► RE-CENTRE after 2 s
```
Direction is predicted from the last normalised error plus 0.3 s of its smoothed velocity; an axis is searched only
if that lead exceeds 0.45 (nearly at the frame edge). The search is the normal PD controller fed a made-up error
of 0.6 in that direction, so it obeys the same calibrated signs, gains and limits. Re-centring uses a
non-overshooting ramp at 0.4 units/s. Both phases are individually switchable and are skipped while motion is paused.
Tested by closed-loop simulation in `tests/test_core.py`.

## 7. Detector design notes
- **Convex hull instead of raw contour** (ball and bow): a highlight, logo or white dots punch holes and notches
  in the colour mask, so the raw contour is unreliable; the hull is stable under rotation and partial occlusion.
- **Enclosing-circle centre** for the ball: a half-shadowed ball is still aimed at its true middle.
- **Low-saturation ring check** (football): separates a real white-and-black ball from a black logo on a coloured ball.
- **Parameter persistence:** tuned values are saved per object to `config/<label>.json` (tennis ball uses
  `tennis_ball_v2.json` so values saved for an older detector cannot silently undo the current defaults).
