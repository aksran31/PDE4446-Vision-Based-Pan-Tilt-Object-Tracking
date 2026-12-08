"""
evaluation.py - logging and analysis of tracking performance.

MetricsLogger writes one CSV row per frame while the tracker runs.
Run this file on a CSV to get the numbers for the README and a plot:

    python -m src.evaluation.evaluation results/run_xxx.csv

Centring error = distance (pixels) between the DETECTED object centre and the
frame centre, only on frames where the object was detected.
loop_ms = time from frame captured to command issued (processing latency).
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

FIELDS = ["t", "fps", "loop_ms", "label", "state", "raw_x", "raw_y",
          "est_x", "est_y", "err_x_px", "err_y_px", "pan_cmd", "tilt_cmd"]


class MetricsLogger:
    """Writes one CSV row per frame."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()

    def log(self, **row):
        def fmt(v):
            if v is None:
                return ""
            return f"{v:.4f}" if isinstance(v, float) else v
        self._writer.writerow({k: fmt(row.get(k)) for k in FIELDS})

    def close(self):
        self._file.close()


def _num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def load_csv(path):
    """Read a log into a list of dicts (numbers converted, blanks = NaN)."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in FIELDS:
                if k not in ("label", "state"):
                    r[k] = _num(r.get(k))
            rows.append(r)
    return rows


def _stats(rows):
    """Statistics for one group of rows."""
    out = {"frames": len(rows)}
    if not rows:
        return out
    detected = [r for r in rows if not math.isnan(r["raw_x"])]
    out["detection_rate_pct"] = 100.0 * len(detected) / len(rows)
    t = np.array([r["t"] for r in rows])
    out["duration_s"] = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    out["fps_mean"] = float(np.nanmean([r["fps"] for r in rows]))
    loop = np.array([r["loop_ms"] for r in rows])
    out["loop_ms_mean"] = float(np.nanmean(loop))
    out["loop_ms_p95"] = float(np.nanpercentile(loop, 95))
    if detected:
        err = np.array([math.hypot(r["err_x_px"], r["err_y_px"]) for r in detected])
        out["err_mean_px"] = float(err.mean())
        out["err_median_px"] = float(np.median(err))
        out["err_rms_px"] = float(np.sqrt((err ** 2).mean()))
        out["err_p95_px"] = float(np.percentile(err, 95))
        out["within_40px_pct"] = float(100.0 * (err <= 40).mean())
    return out


def summarise(rows):
    """Overall statistics plus one block per object label."""
    result = {"all": _stats(rows)}
    for label in sorted({r["label"] for r in rows if r["label"]}):
        result[label] = _stats([r for r in rows if r["label"] == label])
    return result


def format_summary(summary):
    lines = []
    for name, s in summary.items():
        lines.append(f"[{name}]")
        for k, v in s.items():
            lines.append(f"  {k:18s} {v:.2f}" if isinstance(v, float) else f"  {k:18s} {v}")
    return "\n".join(lines)


def plot(rows, out_png, show=False):
    """Error, commands and timing plots."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r["t"] for r in rows])
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, [r["err_x_px"] for r in rows], label="x error")
    ax[0].plot(t, [r["err_y_px"] for r in rows], label="y error")
    ax[0].set_ylabel("centring error (px)")
    ax[0].legend()
    ax[1].plot(t, [r["pan_cmd"] for r in rows], label="pan")
    ax[1].plot(t, [r["tilt_cmd"] for r in rows], label="tilt")
    ax[1].set_ylabel("command (-1..1)")
    ax[1].legend()
    ax[2].plot(t, [r["fps"] for r in rows], label="fps")
    ax2 = ax[2].twinx()
    ax2.plot(t, [r["loop_ms"] for r in rows], color="tab:red", label="loop ms")
    ax[2].set_ylabel("fps")
    ax2.set_ylabel("loop ms")
    ax[2].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    if show:
        plt.show()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Summarise a tracking log CSV.")
    ap.add_argument("csv_path")
    ap.add_argument("--show", action="store_true", help="open the plot window")
    args = ap.parse_args()
    rows = load_csv(args.csv_path)
    if not rows:
        print("Log is empty.")
        return
    text = format_summary(summarise(rows))
    print(text)
    base = Path(args.csv_path).with_suffix("")
    Path(str(base) + "_summary.txt").write_text(text)
    plot(rows, str(base) + ".png", show=args.show)
    print(f"Saved {base}_summary.txt and {base}.png")


if __name__ == "__main__":
    main()
