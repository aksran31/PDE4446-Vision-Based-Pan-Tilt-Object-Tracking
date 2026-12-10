"""
controls.py - the SIMPLE control panel (replaces the raw PID sliders).
 
Main "Controls" window, everything a user normally needs:
  Speed %        how hard the camera chases the object (this is the gain, Kp)
  Max Speed %    top turning speed of the servos (slew limit)
  Deadzone px    no movement while the object is this close to the centre
  Invert Pan     0/1 - flip if the camera turns the WRONG way left/right
  Invert Tilt    0/1 - flip if the camera tilts the WRONG way up/down
  Pan Trim px    move the aim point left/right (camera not mounted dead-centre)
  Tilt Trim px   move the aim point up/down
 
"Advanced" window (key a) for the rest: Ki, Kd, latency, Kalman settings.
 
Keys handled here: x invert pan | y invert tilt | + / - speed | a advanced
Settings are saved to config/controls.json with s and loaded at start-up.
"""
 
import json
 
import cv2
import numpy as np
 
from src import config
 
WIN_CTRL = "Controls"
WIN_ADV = "Advanced"
FILE = config.CONFIG_DIR / "controls.json"
 
KP_AT_100 = 3.0          # Speed 100 % -> Kp 3.0  (default 50 % -> 1.5 = config.KP)
SLEW_AT_100 = 4.0        # Max Speed 100 % -> 4.0 units/s (default 50 % -> 2.0)
TRIM_RANGE = 150         # px
 
SIMPLE = {   # name: (default, min, max)
    "Speed %": (int(round(config.KP / KP_AT_100 * 100)), 0, 100),
    "Max Speed %": (int(round(config.MAX_SLEW_PER_S / SLEW_AT_100 * 100)), 5, 100),
    "Deadzone px": (int(round(config.DEADBAND * config.FRAME_WIDTH / 2)), 0, 80),
    "Invert Pan": (0, 0, 1),
    "Invert Tilt": (0, 0, 1),
    "Pan Trim px": (0, -TRIM_RANGE, TRIM_RANGE),
    "Tilt Trim px": (0, -TRIM_RANGE, TRIM_RANGE),
}
ADVANCED = {
    "Ki x100": (int(config.KI * 100), 0, 100),
    "Kd x100": (int(config.KD * 100), 0, 100),
    "Latency ms": (int(config.LATENCY_S * 1000), 0, 300),
    "KF Accel": (int(config.KF_ACCEL_SIGMA), 1, 3000),
    "KF Meas x10": (int(config.KF_MEAS_SIGMA * 10), 5, 200),
}
 
 
def _noop(_):
    pass
 
 
class Controls:
    def __init__(self, gui=True, invert_pan=False, invert_tilt=False):
        self.gui = gui
        self.values = {k: v[0] for k, v in {**SIMPLE, **ADVANCED}.items()}
        self.load()
        if invert_pan:                    # command-line flags win over the file
            self.values["Invert Pan"] = 1
        if invert_tilt:
            self.values["Invert Tilt"] = 1
        self.adv_open = False
        if gui:
            self._create_main()
 
    # ---------- windows ----------
    def _create_main(self):
        cv2.namedWindow(WIN_CTRL)
        self._bars(WIN_CTRL, SIMPLE)
        panel = np.zeros((185, 520, 3), np.uint8)
        for i, line in enumerate(["0 auto  1 ball  2 football  3 bow",
                                  "x flip pan   y flip tilt   + / - speed",
                                  "space motion on/off   c recentre   k Kalman",
                                  "t tune detector  r reset detector  m masks",
                                  "l light fix  a advanced  s save  f search  h centre",
                                  "q / Esc quit"]):
            cv2.putText(panel, line, (10, 24 + 27 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (200, 200, 200), 1)
        cv2.imshow(WIN_CTRL, panel)
 
    def _bars(self, win, spec):
        for name, (_, lo, hi) in spec.items():
            cv2.createTrackbar(name, win, 0, hi, _noop)
            if lo < 0:
                cv2.setTrackbarMin(name, win, lo)
            cv2.setTrackbarPos(name, win, int(self.values[name]))
 
    def toggle_advanced(self):
        if not self.gui:
            return
        if self.adv_open:
            self.read()                     # keep its last values
            try:
                cv2.destroyWindow(WIN_ADV)
            except cv2.error:
                pass
            self.adv_open = False
        else:
            cv2.namedWindow(WIN_ADV)
            self._bars(WIN_ADV, ADVANCED)
            cv2.imshow(WIN_ADV, np.zeros((1, 420, 3), np.uint8))
            self.adv_open = True
 
    def read(self):
        """Pull the current trackbar positions into self.values."""
        if not self.gui:
            return
        for name in SIMPLE:
            pos = cv2.getTrackbarPos(name, WIN_CTRL)
            self.values[name] = pos
        if self.adv_open:
            if cv2.getWindowProperty(WIN_ADV, cv2.WND_PROP_VISIBLE) < 1:
                self.adv_open = False         # user closed it
            else:
                for name in ADVANCED:
                    self.values[name] = cv2.getTrackbarPos(name, WIN_ADV)
 
    def _set(self, name, value):
        lo, hi = {**SIMPLE, **ADVANCED}[name][1:]
        self.values[name] = int(max(lo, min(hi, value)))
        if self.gui and name in SIMPLE:
            cv2.setTrackbarPos(name, WIN_CTRL, self.values[name])
 
    # ---------- keys ----------
    def handle_key(self, key):
        """Returns a short message if the key was one of ours, else None."""
        if key == ord("x"):
            self._set("Invert Pan", 1 - self.values["Invert Pan"])
            return f"Invert pan {'ON' if self.values['Invert Pan'] else 'OFF'}"
        if key == ord("y"):
            self._set("Invert Tilt", 1 - self.values["Invert Tilt"])
            return f"Invert tilt {'ON' if self.values['Invert Tilt'] else 'OFF'}"
        if key in (ord("+"), ord("=")):
            self._set("Speed %", self.values["Speed %"] + 5)
            return f"Speed {self.values['Speed %']} %"
        if key in (ord("-"), ord("_")):
            self._set("Speed %", self.values["Speed %"] - 5)
            return f"Speed {self.values['Speed %']} %"
        if key == ord("a"):
            self.toggle_advanced()
            return "Advanced window " + ("open" if self.adv_open else "closed")
        return None
 
    # ---------- apply ----------
    def apply(self, servo, kf, rig, frame_w):
        """Push the settings into the controller, filter and rig. Returns latency (s)."""
        v = self.values
        kp = KP_AT_100 * v["Speed %"] / 100.0
        deadband = v["Deadzone px"] / (frame_w / 2.0)
        servo.set_gains(kp, v["Ki x100"] / 100.0, v["Kd x100"] / 100.0, deadband)
        servo.sign_pan = config.PAN_SIGN * (-1.0 if v["Invert Pan"] else 1.0)
        servo.sign_tilt = config.TILT_SIGN * (-1.0 if v["Invert Tilt"] else 1.0)
        rig.max_slew = max(0.1, SLEW_AT_100 * v["Max Speed %"] / 100.0)
        kf.accel_sigma = float(max(1, v["KF Accel"]))
        kf.meas_sigma = max(0.5, v["KF Meas x10"] / 10.0)
        return v["Latency ms"] / 1000.0
 
    def trim(self):
        return self.values["Pan Trim px"], self.values["Tilt Trim px"]
 
    def summary(self):
        v = self.values
        return (f"Speed {v['Speed %']}%  inv pan {'ON' if v['Invert Pan'] else 'off'}"
                f"  inv tilt {'ON' if v['Invert Tilt'] else 'off'}"
                f"  trim ({v['Pan Trim px']:+d},{v['Tilt Trim px']:+d})")
 
    # ---------- save / load ----------
    def load(self):
        try:
            data = json.loads(FILE.read_text())
        except (OSError, ValueError):
            return
        for k in self.values:
            if k in data:
                self.values[k] = int(data[k])
 
    def save(self):
        config.CONFIG_DIR.mkdir(exist_ok=True)
        FILE.write_text(json.dumps(self.values, indent=2))
        print(f"Saved {FILE}")
 
    def close(self):
        if self.adv_open:
            try:
                cv2.destroyWindow(WIN_ADV)
            except cv2.error:
                pass
 