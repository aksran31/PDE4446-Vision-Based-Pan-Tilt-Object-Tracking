# PDE4446 – Vision-Based Pan-Tilt Object Tracking

A real-time Python computer vision and control system developed for **PDE4446 Sensing and Control** (Middlesex University Dubai). The system detects and tracks three distinct target objects using a USB webcam and sends smooth, rate-limited pan-tilt commands over serial to an Arduino running the unmodified `PanTiltSerial` firmware[cite: 1].

---

## 1. System Architecture & Data Flow

```text
USB Webcam (640x480 @ 30 FPS)
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│ Multi-Object Detection Layer (src/vision/)              │
│  • Object A (tennis_ball.py): HSV + Circularity + ORB   │
│  • Object B (football.py): Dark Patch + Bright Surround │
│    Contrast + Radial/Cluster Circle Fit + ORB           │
│  • Object C (bow_clip.py): Deep Purple HSV + White      │
│    Polka-Dot Blob Verification + ORB                    │
└─────────────────────────────────────────────────────────┘
        │  Raw Centroid (cx, cy) & Bounding Outline
        ▼
┌─────────────────────────────────────────────────────────┐
│ Predictive Filtering (SmoothPositionKalman)             │
│  • 4-state constant-velocity Kalman Filter (x, y, vx, vy)│
│  • Smooths detection jitter & bridges missed frames     │
└─────────────────────────────────────────────────────────┘
        │  Filtered Target Coordinates (fx, fy)
        ▼
┌─────────────────────────────────────────────────────────┐
│ Pan-Tilt Control & Serial Interface (SafePanTilt)       │
│  • Proportional error calculation with pixel deadband   │
│  • Slew-rate limiter to prevent servo overshoot/damage  │
│  • Clamps commands to [-1.0, +1.0] & reads 'OK' ack     │
└─────────────────────────────────────────────────────────┘
        │  "pan tilt\n" @ 115200 baud
        ▼
Arduino Pan-Tilt Rig (PanTiltSerial Firmware)
```

### Target Objects & Detection Justification
1. **Object A – Orange Ball (`src/vision/tennis_ball.py`):** Uses Gaussian smoothing, HSV colour thresholding, morphological filtering, and circularity/solidity validation to isolate the distinct orange sphere while rejecting background noise[cite: 1, 11].
2. **Object B – Black-and-White Stress Football (`src/vision/football.py`):** Because black-and-white patterns cannot rely on colour segmentation alone, this detector locates dark hexagonal/pentagonal patches verified by bright white surrounding ball pixels, combined with ORB keypoints and a circular boundary estimate[cite: 1].
3. **Object C – Deep Purple Polka-Dot Bow Clip (`src/vision/bow_clip.py`):** A non-spherical fabric object whose silhouette changes under rotation. Combines deep-purple HSV segmentation, contour approximation, white polka-dot blob verification inside the candidate region, and ORB keypoints[cite: 1].

---

## 2. Repository Structure

```text
PDE4446-Vision-Based-Pan-Tilt-Object-Tracking/
├── models/                     # Reference images for ORB feature matching
│   ├── bow_ref.png
│   ├── football_ref.png
│   └── tennisball_ref.png
├── src/
│   └── vision/
│       ├── tennis_ball.py      # Standalone Object A detector
│       ├── football.py         # Standalone Object B detector
│       ├── bow_clip.py         # Standalone Object C detector
│       └── combined_tracker.py # Integrated multi-object detector, Kalman filter & serial controller
├── tools/
│   ├── camera_preview.py       # Webcam index & feed verification
│   └── project_check.py        # Environment & dependency verification
├── logs/                       # Tracking & command logs
├── recordings/                 # Recorded test videos for offline replay
├── results/                    # Performance plots & evaluation outputs
├── requirements.txt            # Python dependencies
└── README.md
```

---

## 3. Setup & Installation

* Clone the repository and open it in VS Code:
  ```powershell
  git clone [https://github.com/aksran31/PDE4446-Vision-Based-Pan-Tilt-Object-Tracking.git](https://github.com/aksran31/PDE4446-Vision-Based-Pan-Tilt-Object-Tracking.git)
  cd PDE4446-Vision-Based-Pan-Tilt-Object-Tracking
  ```

* Activate the virtual environment and verify packages:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  python tools/project_check.py
  ```
  *(Required libraries: `opencv-python`, `numpy`, `pyserial`, `scipy`, `matplotlib`.)*[cite: 1]

* Check webcam connection:
  ```powershell
  python tools/camera_preview.py
  ```
  By default, `CAMERA_INDEX = 1` is configured for the external USB webcam (`640x480`) using DirectShow (`cv2.CAP_DSHOW`)[cite: 1].

---

## 4. How to Run

### A. Run Individual Object Detectors (Webcam Only)
Test each detector independently before running the full pipeline:
```powershell
python -m src.vision.tennis_ball
python -m src.vision.football
python -m src.vision.bow_clip
```
* Press **`s`** in `football.py` to capture/update `models/football_ref.png`.
* Press **`q`** in any window to exit cleanly.

### B. Run the Combined Tracker (Simulation / Webcam Mode)
With `ENABLE_SERIAL = False` in `src/vision/combined_tracker.py`, run:
```powershell
python -m src.vision.combined_tracker
```
This runs all three detectors automatically, applies the Kalman filter, and displays live FPS, target coordinates, and simulated pan/tilt commands without requiring the Arduino rig[cite: 1].

### C. Connect & Run on the Physical Pan-Tilt Rig
1. Connect the USB camera and the Arduino (pre-flashed with [PanTiltSerial](https://github.com/MrRox1337/PanTiltSerial)) to the PC[cite: 1].
2. Check Device Manager on Windows for the Arduino COM port (e.g., `COM3` or `COM4`).
3. In `src/vision/combined_tracker.py`, set:
   ```python
   ENABLE_SERIAL = True
   SERIAL_PORT = "COM3"  # Update to your Arduino's COM port
   ```
4. Launch the tracker:
   ```powershell
   python -m src.vision.combined_tracker
   ```
5. **Direction Calibration:** If pan or tilt moves away from the object instead of centring it, invert the sign of `err_x` or `err_y` inside `SafePanTiltController.step_toward_target()`[cite: 1]. On exit (`q`), the controller automatically returns the rig to `0.000 0.000`.

---

## 5. Performance Measurements *(Update After Lab Rig Testing)*

| Metric | Object A (Orange Ball) | Object B (Football) | Object C (Bow Clip) |
| :--- | :---: | :---: | :---: |
| **Average Frame Rate (FPS)** | *TBD (e.g., ~30 FPS)* | *TBD* | *TBD* |
| **Mean Centring Error (px)** | *TBD* | *TBD* | *TBD* |
| **Kalman Jitter Reduction** | *TBD* | *TBD* | *TBD* |

---

## 6. Updating GitHub

Run these commands in your VS Code PowerShell terminal to stage, commit, and push your changes[cite: 1]:

```powershell
git status
git add README.md models/ src/vision/
git commit -m "Add multi-object detectors, Kalman pan-tilt tracker, reference images, and README"
git push origin main
```