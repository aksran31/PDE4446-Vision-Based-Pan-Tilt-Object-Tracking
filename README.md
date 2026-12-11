# PDE4446 – Vision-Based Pan-Tilt Object Tracking

A real-time Python system that finds an object in a USB-camera image and drives a two-servo
pan-tilt rig (Arduino running the **unmodified** [PanTiltSerial](https://github.com/MrRox1337/PanTiltSerial)
firmware) so the object stays centred in the frame while it is moved by hand.
Coursework for **PDE4446 Sensing and Control**, Middlesex University Dubai.

| Object | What it is | Detection approach |
|---|---|---|
| **A** | Tennis ball | HSV colour mask → fill holes → convex-hull roundness, fill and solidity tests |
| **B** | Small black-and-white stress-ball football | Dark panels surrounded by bright, low-saturation ball surface, clustered into a circle; ORB feature check against a reference image |
| **C** | Purple polka-dot **bow hair clip** (not spherical) | Purple HSV mask → score by white-dot share and solidity → convex hull for a stable centre |

**Links**
- **Git repository:** https://github.com/aksran31/PDE4446-Vision-Based-Pan-Tilt-Object-Tracking
- **Demonstration video (5 min):** https://drive.google.com/file/d/1xuvLnm0NXke4fp6BY4aJqZ4CEmB9hDqI/view?usp=sharing

**Documentation map:** this README (overview, how to run, results) ·
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (design and data flow in depth) ·
[docs/EVALUATION.md](docs/EVALUATION.md) (how every number was measured, run-by-run data) ·
[docs/evidence/](docs/evidence/) (plots, summaries, logged command files).

---

## 1. Coursework requirements → where to find them

| Requirement | Where it is met |
|---|---|
| Detect Object A, show position on screen | `src/vision/tennis_ball.py`, overlay in `src/interface/main.py` |
| Position → pan/tilt in −1…+1 | `src/tracking/pid_controller.py` (`PanTiltServo`) |
| Commands over serial | `src/hardware/pan_tilt_controller.py` (`SerialRig`) |
| Object B, simple switching and tuning | keys `0–3` switch object; `t` opens live trackbars; `r` resets; `s` saves |
| Smooth tracking (filter + PID) | Kalman filter + velocity-form PD controller |
| Sensible serial use | clamp, slew limit, send-rate limit, keep-alive, `OK` counting |
| Hold steady when object not seen | servo command is frozen unless a real detection exists (§3.5) |
| Overlay: detection, centre, commands | `draw_overlay()` in `main.py` |
| Logged centring error and FPS | `results/run_*.csv`, summarised by `src/evaluation/evaluation.py` (§7) |
| Kalman filter, effect shown | `src/tracking/kalman_tracker.py`; before/after in §7.3 |
| Object C, non-spherical, justified | `src/vision/bow.py`, justification in §2.3 |
| UI to tune / switch / monitor | OpenCV windows: tracker, controls, tuner, mask panel (§5) |
| Test tools without the rig | `MockRig`, `--source <video>`, `--headless`, `tools/`, `tests/` (§6) |
---

## 2. Detection approach

All three detectors share a base class (`src/vision/base.py`) that provides HSV conversion
(with optional lighting normalisation), saving/loading of tuned values to `config/*.json`, and a
common `Detection` result (centre, outline, bounding box, area, score 0–1). Classical computer
vision was chosen over a neural detector because it runs in **2–5 ms per frame per detector** on a
laptop CPU (measured, §7.1) – leaving most of the ~33 ms frame budget for control – and because every
parameter is visible and tunable live in the lab lighting.

### 2.1 Object A – tennis ball (`tennis_ball.py`)
1. HSV threshold, wide enough to include the shadowed side of the ball.
2. Morphological open/close, then **fill holes** – a shiny highlight or printed logo is not ball-coloured,
   and without this the mask becomes a ring/crescent that fails the roundness test.
3. Shape tests on the **convex hull** (circularity, solidity, fill ratio against the enclosing circle). Arms
   and hands form low-fill blobs and are rejected.
4. Centre = centre of the enclosing circle, so a half-shadowed ball is still aimed at its middle.

### 2.2 Object B – football (`football.py`)
Colour alone is unreliable for a black-and-white ball, so the detector uses **pattern and contrast**:
find dark patches, require the ring of pixels around each patch to be bright and **low saturation**
(white ball surface – this rejects the black logo on an orange ball), cluster nearby valid patches, fit a
circle to the cluster, and confirm with **ORB feature matches** against `models/football_ref.png`
(matches only count near the patch cluster).

### 2.3 Object C – purple polka-dot bow clip (`bow.py`)
*Why this object:* it is clearly **non-spherical** (a bow with a pinched middle), strongly coloured, and
carries a repeated white-dot pattern – so colour, shape and texture can each be exploited.
*How its shape affects tracking:* the visible outline changes as the clip rotates (bow face-on, edge-on,
tilted), so the contour centroid and bounding box wobble. To keep the aimed point stable the detector
uses the **convex hull** of the purple region (which changes far less with rotation than the raw
contour) and scores each candidate by its **white-dot share** and **solidity**. With the generic defaults a candidate must also contain at
least 2 % white-dot pixels; the tuned settings in `main2.py` relax the dot thresholds, lower the minimum area to 500 px² and switch that hard
filter off (the dots still raise the score) – this lifted detection on the labelled set from 32.5 % to 95.2 %. The Kalman filter (§3.2)
absorbs the remaining wobble.
*Why not a YOLO model:* a learned detector would need training data and a GPU or ~10× the CPU time per
frame to stay real-time; the colour + dot signature is distinctive enough, runs in ~3 ms, and is tunable
live. (The labelled image set in `docs/` is used only to tune and **evaluate** these classical detectors;
no model is trained.)

### 2.4 Why there is no background removal
Background subtraction needs a fixed camera. Here the **camera moves with the rig**, so the whole
background shifts every time the servos turn and a static background model would be invalid. Detection is
therefore based on the object's own appearance (colour, shape, texture). For demos, a plain cloth or sheet
of paper behind the object makes the masks cleaner.

### 2.5 Choosing the object – `ObjectClassifier`
In *auto* mode all three detectors run each frame and the highest score wins; a different object must win
for 5 consecutive frames (and beat the current one by a margin) before the label switches, to stop
flicker. Fixed modes (`--mode tennis_ball|football|bow`) run only that detector – faster and more robust
when you know which object you are showing.

---

## 3. System design and data flow

```text
 USB camera (640×480)                                        results/run_*.csv  (every frame)
        │                                                              ▲
        ▼                                                              │
 ┌──────────────────┐  Detection(label, centre, outline, score)        │
 │ ObjectClassifier │──────────────┐                                    │
 │ 3 detectors      │              ▼                                    │
 └──────────────────┘     ┌────────────────┐  state: ACQUIRING/TRACKING/COASTING/LOST
                          │ KalmanTracker  │──────────────┐             │
                          │ x, y, vx, vy   │              ▼             │
                          └────────────────┘      ┌──────────────────┐  │
                           (predict_ahead)        │ error from aim   │  │
                                                  │ → normalised ±1  │  │
                                                  └────────┬─────────┘  │
              TRACKING ────────────────────────────────────┤            │
                                                           ▼            │
                                                ┌───────────────────┐   │
   object lost ──► LostTargetBehavior ─────────►│  PanTiltServo     │   │
   (search, then re-centre)                     │  PD, dead-band    │───┘
                                                └─────────┬─────────┘
                                                          ▼
                                                ┌───────────────────┐
                                                │ rig.command()     │ clamp ±0.9 · slew limit
                                                │ (BaseRig)         │ 40 Hz cap · 0.5 s keep-alive
                                                └─────────┬─────────┘
                                                          ▼  "pan tilt\n"  115200 baud
                                           Arduino + PanTiltSerial firmware  → replies "OK"
                                           (SerialRig counts OK; stops sending if 4 are outstanding)
```

### 3.1 Capture and detection
`main.py` reads a camera index or a video file (`--source`). Each frame goes to the classifier, which
returns the chosen object's `Detection` (or `None`).

### 3.2 Kalman filter (`kalman_tracker.py`)
A 4-state **constant-velocity Kalman filter** (x, y, vx, vy) fed with the detected centre. It provides:
- **smoothing** of detector jitter (so the servos do not twitch),
- **bridging** of missed frames – it keeps predicting for up to 10 frames (`COASTING`), then reports `LOST`,
- **gating** – a detection more than 200 px from the prediction is treated as false and ignored (unless it
  repeats 10 times, then the track re-initialises),
- **confirmation** – a *new* track only starts after 3 consistent detections (`ACQUIRING`), so a one-frame
  false positive can never move the camera,
- **latency compensation** – `predict_ahead(LATENCY_S)` extrapolates along the estimated velocity. It is
  implemented but **set to 0 by default** (`LATENCY_S`), because with the camera on the moving rig the image
  velocity includes the camera's own motion; raise it once tracking is stable.

### 3.3 Control (`pid_controller.py`)
The firmware wants an **absolute position** (−1…+1), not a speed, so the controller is **velocity form**:

```
error    = (target − frame centre) / (half frame size)          # −1…+1 per axis
velocity = Kp·error + Ki·∫error + Kd·d(error)/dt                # units per second
command  = command + sign · velocity · dt        (then clamped to ±0.9)
```
The camera is on the servos, so moving them reduces the image error; when the object is centred the error
(and the command change) goes to zero. A soft **dead-band** (`DEADBAND = 0.03` ≈ ±10 px horizontally,
±7 px vertically) stops twitching near the centre. Default gains are deliberately gentle (`KP = 0.8`,
`KI = KD = 0`). `PAN_SIGN`/`TILT_SIGN` in `config.py` encode the measured rig direction (§4.2).

### 3.4 Serial safety layer (`pan_tilt_controller.py`)
Every command goes through `BaseRig.command()`:

| Safeguard | Value (`config.py`) |
|---|---|
| Clamp to software limits | ±0.9 (firmware range is ±1.0) |
| Slew-rate limit | 1.0 unit/s |
| Send-rate cap (no flooding) | 40 commands/s |
| Keep-alive resend | every 0.5 s (the firmware detaches idle servos) |
| `OK` acknowledgement | every `OK` is counted; sending is held back while 4 commands are unacknowledged (if no `OK` arrives for 0.5 s it assumes replies were lost and retries) |
| Serial errors | caught, shown on screen (`RIG ERROR`), never crash the loop |
| Shutdown | rig glides back to 0, 0 |

`MockRig` uses the same safety layer but writes nothing, so the whole pipeline can be tested without hardware.

### 3.5 Behaviour when the object is not detected
1. **Hold steady.** The servo is driven **only while the state is `TRACKING`** – never during `COASTING`,
   `ACQUIRING` or `LOST`. The camera does not move erratically on a missed frame.
2. **Predictive search (optional, `f` to toggle).** If the object vanished while heading off-screen, the camera
   sweeps that way for up to 1.5 s to try to catch it. The direction comes from the last position plus
   velocity, and it re-uses the calibrated PD controller so it obeys the same signs and limits.
3. **Return to centre (optional, `h` to toggle).** If it is still not found, after a short wait the camera
   eases back to 0, 0 at 0.4 units/s.
Both can be switched off (`--no-search`, `--no-recentre`) to show pure hold-steady behaviour. Logic and tests:
`src/tracking/lost_target.py`.

### 3.6 Direction watchdog
`DirectionWatch` detects the signature of a reversed axis (command moving, error growing, command pinned at
the end stop). It raises a red on-screen warning **and pauses motion** until you resume with the space key.

---

## 4. Setup and running

### 4.1 Install
```bash
git clone https://github.com/aksran31/PDE4446-Vision-Based-Pan-Tilt-Object-Tracking.git
cd PDE4446-Vision-Based-Pan-Tilt-Object-Tracking
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python tools/project_check.py       # checks folders and packages
```
Libraries: `opencv-python` (capture, colour/shape processing, ORB, UI windows), `numpy` (Kalman/linear algebra),
`pyserial` (rig link), `matplotlib` (result plots), `pytest` (tests). Only these are needed.

### 4.2 Calibrate the rig direction (once)
```bash
python tools/serial_test.py --list              # find the Arduino port
python tools/serial_test.py --port COM13        # sends pan/tilt test moves; expect "OK" replies
```
Watch the camera from behind. Tracking needs: **object right of centre → camera turns right; object below
centre → camera looks down.** On this rig, **positive pan turned the camera left and positive tilt looked up**
(the firmware inverts tilt), the opposite of what tracking needs, so `PAN_SIGN = -1.0` and `TILT_SIGN = -1.0`
in `src/config.py`. Set the signs **only there** (not also with `x`/`y` or `--invert-*`).
Before this was calibrated the camera ran to the end stops as soon as tracking began.

> **Troubleshooting – saved settings override `config.py`.** Pressing `s` in the tracker saves the slider values
> (including *Invert Pan/Tilt*) to `config/controls.json`, which is loaded at the next start. If the camera runs
> away after a fresh checkout, delete `config/controls.json` (or make sure *Invert Pan* and *Invert Tilt* read 0 in
> the Controls window), otherwise the saved inversion flips the calibrated sign a second time.

### 4.3 Run
```bash
# no hardware: replay a recording through the full pipeline with the mock rig
python -m src.interface.main --source recordings/synthetic_ball.avi --loop --mode tennis_ball

# webcam, mock rig
python -m src.interface.main --source 0

# real rig  (--rig serial is REQUIRED, the default is the mock rig)
python -m src.interface.main --rig serial --port COM13 --source 1 --mode football --lock-exposure
```
Camera indices differ per machine; `--source` must be the camera mounted **on the rig**. `--list-ports` lists
serial ports. On Linux the port looks like `/dev/ttyACM0` (add yourself to the `dialout` group).

**`main2.py`** is a thin wrapper around `main.py` (same pipeline, same flags) that additionally applies
detector parameter overrides **tuned on the labelled image set** – at present for the bow clip, which improves
from 32.5 % to 95.2 % detection on that set (§7.1). Use it for Object C:
`python -m src.interface.main2 --rig serial --port COM13 --mode bow`.

### 4.4 Keys
`0` auto · `1` tennis ball · `2` football · `3` bow · `k` Kalman on/off · `space` motion on/off · `c` re-centre ·
`+`/`−` speed · `x`/`y` flip pan/tilt · `t` tune detector · `r` reset detector · `m` mask window · `l` lighting fix ·
`a` advanced control sliders · `f` predictive search · `h` auto-centre when lost · `s` save settings · `q`/`Esc` quit.
Useful flags: `--no-kalman`, `--headless`, `--record out.avi`, `--log file.csv`, `--lock-exposure`, `--light-fix`.

---

## 5. User interface
- **Tracker window:** detected outline and score, raw centre (red dot), Kalman estimate (blue ring), frame
  centre cross and a 40 px "centred enough" circle, pan/tilt commands, FPS and loop time, rig status
  (`sent / ack / pending`), tracking state, and warnings.
- **Controls window:** sliders for Speed %, Max Speed %, Deadzone px, Invert Pan/Tilt, Pan/Tilt Trim px (and, under `a`, Ki, Kd, Latency ms and the Kalman noise settings), plus the key reference.
- **Tune window (`t`):** one trackbar per detector parameter with the live mask.
- **Mask panel (`m`):** the three detectors' masks side by side.

---

## 6. Development and testing tools (no rig needed)

| Tool | Purpose |
|---|---|
| `MockRig` / `--rig mock` | receives the same commands as the real rig, moves nothing |
| `--source video.avi [--loop] [--headless]` | replay a recording through the full pipeline |
| `tools/record_video.py` | record webcam clips to replay later |
| `tools/make_test_video.py` | generate `recordings/synthetic_ball.avi` (moving ball, noise, 0.5 s disappearance) |
| `results/run_*.csv` | per-frame log: time, FPS, loop ms, label, state, raw/estimated position, error, pan/tilt command |
| `src/evaluation/evaluation.py` | summarise a log and plot it |
| `tools/eval_dataset.py` | measure detectors on the labelled image set |
| `tools/detector_test.py` | tune one detector on its own |
| `tools/calibrate_rig.py`, `serial_test.py`, `camera_preview.py` | rig and camera bring-up |
| `tests/test_core.py` | 12 automated tests: detectors, Kalman follow/bridge/reject, servo dead-band and clamp, rig limits and slew, sign calibration, return-to-centre, predictive search (closed-loop simulation) |

```bash
python -m pytest                                              # automated tests
python -m src.evaluation.evaluation results/run_xxx.csv      # summary + PNG
```

---

## 7. Performance results

All numbers below were measured on this project's own code and data. How each was obtained is in
[docs/EVALUATION.md](docs/EVALUATION.md).

### 7.1 Detector accuracy on the labelled image set (offline)
`python tools/eval_dataset.py` – 366 labelled images; "correct" means the detection centre lies inside the labelled box.

| Object | Images | Detected | Correct (centre in box) | Detector time |
|---|---|---|---|---|
| A – ball (orange stand-in) | 97 | 89 (91.8 %) | 89 (91.8 %) | 1.9 ms |
| B – football | 103 | 30 (29.1 %) | 30 (29.1 %) | 4.5 ms |
| C – bow, `main.py` defaults | 166 | 54 (32.5 %) | 54 (32.5 %) | 3.1 ms |
| C – bow, `main2.py` overrides | 166 | 158 (95.2 %) | 158 (95.2 %) | 3.4 ms |

Every detection that fires is in the right place (correct = detected), so the detectors are *precise*; the
football's weakness is **recall** – it is missed on ~71 % of this image set (see §9).

### 7.2 Frame rate and latency (logged live sessions)
Across 12 logged sessions longer than 30 s on 10 Dec 2026: **median 24.4 fps** (range 18.8–28.6), **median loop time
32 ms** (range of session means 26–59 ms; 95th percentile ≈ 45 ms in the best session). Detection itself takes 2–5 ms, so the
rest of the loop is camera capture, drawing and the UI.

### 7.3 Effect of the Kalman filter
Replaying `recordings/synthetic_ball.avi` (ball moving with image noise, hidden for 0.5 s) with the Kalman filter
off vs on (`docs/evidence/kalman_on.csv` / `kalman_off.csv`):

| | Filter off | Filter on |
|---|---|---|
| Frame-to-frame jitter (RMS of 2nd difference) | 1.03 px | **0.37 px** (−64 %) |
| Missed frames during the 0.5 s disappearance | 14 with no estimate | 10 of 14 **bridged** (coasting) |

![Kalman on/off](docs/evidence/kalman_on_off.png)

This is a synthetic recording, so it shows the filter's behaviour rather than live rig performance.

### 7.4 Centring accuracy (logged live sessions)
Best logged session (`docs/evidence/session_20261210_194451.*`, 239 s, football + bow):

| Metric (frames with a detection) | All | Bow | Football |
|---|---|---|---|
| Detection rate | 44.0 % | 96.6 % | 28.2 % |
| Mean / median error | 72.7 / 64.0 px | 61.5 / 53.0 px | 85.3 / 76.4 px |
| 95th-percentile error | 158.8 px | 129.6 px | 175.1 px |
| Within 40 px of centre | 25.2 % | 33.4 % | 16.0 % |

Error is the distance of the detected object from the frame centre, in pixels of a 640 × 480 frame.
**Honest reading:** the rig follows the objects and the bow is detected reliably, but centring is
approximate (median error ≈ 60 px ≈ 9 % of the frame width) and the football is only detected in ~28 % of
frames – the same weakness the offline test shows. Gains are intentionally gentle for safety.

---

## 8. Repository layout
```text
src/
  config.py                  all tunable settings
  vision/                    base.py · tennis_ball.py · football.py · bow.py
  tracking/                  kalman_tracker.py · pid_controller.py · object_classifier.py · lost_target.py
  hardware/                  pan_tilt_controller.py  (BaseRig, MockRig, SerialRig)
  interface/                 main.py (the system) · main2.py · controls.py · tuner.py · mask_panel.py
  evaluation/                evaluation.py  (log summary + plots)
tools/                       bring-up, recording, calibration, dataset evaluation
tests/                       test_core.py
models/                      reference images for ORB matching
config/                      saved detector tuning (json)
docs/                        ARCHITECTURE.md · EVALUATION.md · evidence/ · images/ + labels/ (labelled set)
recordings/  results/        replay videos · per-run CSV logs
```
`docs/images` and `docs/labels` hold 366 labelled images in YOLO box format. They are used by
`tools/eval_dataset.py` and were used to tune thresholds (e.g. the bow overrides in `main2.py`).

---

## 9. Limitations and known issues
- **Football (Object B) recall is low (~29 %)** both offline and in live logs. It relies on dark-patch contrast,
  which degrades in dim or uneven lab light. Using fixed mode (`--mode football`), `--lock-exposure`, the lighting
  fix (`l`) and a plain background helps; it is the main area for further work.
- **Object A was developed on an orange ping-pong ball.** The colour range (hue 5–32) was tuned on that ball. The lighting conditions, however, may cause a change in the range

  So on the ball re-tune with `t` (raise
  *High H*, adjust *Low S*) and save with `s`; the shape tests are unchanged.
- **Centring accuracy is modest** (§7.4) and no live comparison of Kalman on vs off on the rig was logged;
  latency compensation (`LATENCY_S`) is off by default.
- **Lost-target search/re-centre** moves the camera on purpose; switch it off to show strictly hold-steady behaviour.
- Bow tuning lives in `main2.py`; `main.py` uses the generic defaults.
- Skin tones can resemble the orange ball's hue; the roundness and fill tests reject most arms, not every case.

---

## 10. Development history
Work progressed in stages (see `git log`): environment and camera preview → individual detectors
(tennis ball, football, bow) → combined detection → modular rewrite with classifier, Kalman filter, PD controller
and safe rig layer → mask panel, controls and evaluation tools → false-detection hardening (confirmation frames,
direction watchdog) → rig calibration fix (sign inversion) → lost-target search and re-centre.
