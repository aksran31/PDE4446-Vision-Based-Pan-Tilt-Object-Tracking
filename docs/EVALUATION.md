# Evaluation: how the numbers were obtained

All figures in the README come from the commands below, run on the committed code and data.

## 1. Detector accuracy – `python tools/eval_dataset.py [--main2]`
- **Data:** 366 labelled images in `docs/images` (97 orange-ball, 103 football, 166 bow-clip) with YOLO-format
  boxes in `docs/labels`. The set is used only to tune and evaluate the classical detectors; no model is trained.
- **Method:** the expected object comes from the file name. Each of the three detectors runs on every image.
  *Detected* = the expected detector returned a detection. *Correct* = its centre lies inside the labelled box.
  *Other fired* = a different detector also fired. Time is the mean `detect()` time per image on the development laptop CPU.
- **Results:**

| Object | Images | Detected | Correct | Other detector fired | ms/image |
|---|---|---|---|---|---|
| ball (orange stand-in) | 97 | 89 (91.8 %) | 89 (91.8 %) | 0 | 1.9 |
| football | 103 | 30 (29.1 %) | 30 (29.1 %) | 1 | 4.5 |
| bow, `main.py` defaults | 166 | 54 (32.5 %) | 54 (32.5 %) | 1 | 3.1 |
| bow, `main2.py` overrides | 166 | 158 (95.2 %) | 158 (95.2 %) | 1 | 3.4 |

- **Caveats:** images are single frames (no motion blur); the ball set is an orange ping-pong ball, not the
  yellow-green tennis ball; "other fired" is the only false-positive indicator, because the set contains no
  background-only images (`tests/` separately checks that a plain background gives no detection).

## 2. Kalman filter effect – replay of a recording
```bash
python tools/make_test_video.py          # synthetic_ball.avi: 20 s, moving ball, Gaussian noise, hidden 8.0–8.5 s
python -m src.interface.main --source recordings/synthetic_ball.avi --mode tennis_ball --headless --log docs/evidence/kalman_on.csv
python -m src.interface.main --source recordings/synthetic_ball.avi --mode tennis_ball --headless --no-kalman --log docs/evidence/kalman_off.csv
```
- **Jitter** = RMS of the second difference of the position (`x[t] − 2x[t−1] + x[t−2]`) in px, over frames where
  a value exists. Raw detections: **1.03 px**; Kalman estimate: **0.37 px**.
- **Bridging:** the ball is hidden for 14 frames (0.5 s at 30 fps), and the detector reports nothing for all 14. With the
  filter off none of them has a position; with it on, 10 are filled by prediction (`COASTING`) before it gives up
  (`KF_MAX_MISSES = 10`).
- **Limitation:** synthetic data with a smooth path – it demonstrates the filter's behaviour, not a live rig result.

## 3. Frame rate, latency and centring error – logged sessions
- **Logging:** `main.py` writes one CSV row per frame: `t, fps, loop_ms, label, state, raw_x, raw_y, est_x, est_y,
  err_x_px, err_y_px, pan_cmd, tilt_cmd`. `fps` is the instantaneous loop rate and `loop_ms` the time spent per
  loop iteration (including drawing).
- **Summary:** `python -m src.evaluation.evaluation results/run_<id>.csv` prints and saves a summary and a plot.
  *Centring error* = Euclidean distance (px) between the detected object and the frame centre, over frames
  where the object was detected. *Within 40 px* is the share of those frames inside the white circle drawn on screen.
- **Population:** the 12 sessions of 10 Dec 2026 that are at least 30 s long. Frame rate: median 24.4 fps
  (18.8–28.6). Mean loop time: median 32 ms (26–59). Detection rate per session 33–66 % (mixed objects; the football
  dominates the low values). Session mean error 73–210 px; within 40 px 1–28 %.
- **Best session:** `docs/evidence/session_20261210_194451_summary.txt` (and `.png`) – 239 s, mean error 72.7 px,
  median 64.0 px, 95th percentile 158.8 px, 25.2 % within 40 px; bow detected in 96.6 % of its frames, football 28.2 %.
- **Caveats:** the session logs mix objects and operating settings (they record what was classified, not the
  ground-truth object), they include the periods when the operator was changing settings, and some predate the rig sign
  calibration (for example the first session of the day has the pan command at the end stop 98 % of the time). They should be read as indicative of reliability rather
  than as a controlled accuracy trial. A clean trial per object (30–60 s, one object, fixed mode, rig attached)
  is the better evidence; add it with `python -m src.evaluation.evaluation results/run_<id>.csv` and commit the PNG.

## 4. Automated tests – `python -m pytest`
12 tests: tennis-ball detection at the right place; plain background gives no detection; auto-identification;
Kalman follows, bridges gaps and rejects false detections; servo dead-band, clamp and hold; rig limits and slew;
calibrated signs push the camera toward the object; return-to-centre never overshoots; predictive search follows a
ball pulled out of frame, does not trigger near the centre, and stops when the ball is found (closed-loop simulation).

## 5. How to add a new measured run
1. Record: `python -m src.interface.main --rig serial --port COM13 --source 1 --mode <object> --lock-exposure --record clip.avi`
2. Summarise: `python -m src.evaluation.evaluation results/run_<id>.csv`
3. Force-add the evidence (results are git-ignored): `git add -f results/run_<id>.csv results/run_<id>.png results/run_<id>_summary.txt`
