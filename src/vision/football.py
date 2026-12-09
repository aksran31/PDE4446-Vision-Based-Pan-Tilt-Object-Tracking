"""
football.py - Object B detector: finds dark hexagon/pentagon panels surrounded
by bright white ball pixels, estimates a circular outline around the cluster,
and uses ORB features from models/football_ref.png to support matching.
"""

import cv2
import numpy as np

from src import config
from src.vision.base import BaseDetector, Detection
from src.vision.base import BaseDetector, contour_to_detection
REF_PATH = config.ROOT / "models" / "football_ref.png"


class FootballDetector(BaseDetector):
    label = "football"
    DEFAULTS = {
        "Dark T1": (95, 255),
        "Dark T2": (120, 255),
        "Ring Bright Min": (145, 255),
        "Contrast Min": (45, 200),
        "Min Patches": (2, 10),
        "Min Ref Match": (8, 50),
    }

    def __init__(self, ref_path=REF_PATH):
        super().__init__()
        self.orb = cv2.ORB_create(nfeatures=400, scaleFactor=1.2, nlevels=6)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.ref_descriptors = None
        self._load_reference(ref_path)

    def _load_reference(self, ref_path):
        path = config.ROOT / ref_path if not isinstance(ref_path, type(REF_PATH)) and str(ref_path).startswith("models/") else config.ROOT / Path(ref_path).name if isinstance(ref_path, str) and not Path(ref_path).is_absolute() else REF_PATH
        # Prefer explicit REF_PATH first, then fallback to relative path if passed
        candidates = [REF_PATH]
        try:
            p_obj = Path(ref_path)
            if p_obj not in candidates:
                candidates.insert(0, p_obj)
        except Exception:
            pass

        for cand in candidates:
            if cand.exists():
                ref_img = cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
                if ref_img is not None and ref_img.size > 0:
                    _, des = self.orb.detectAndCompute(
                        cv2.GaussianBlur(ref_img, (3, 3), 0), None
                    )
                    if des is not None and len(des) >= 2:
                        self.ref_descriptors = des
                        print(f"[football] feature check enabled ({len(des)} reference features)")
                        return

    def _has_bright_ball_surround(self, gray, contour, ring_bright_min, contrast_min):
        """Checks if pixels immediately surrounding the dark patch are bright white ball pixels."""
        h_img, w_img = gray.shape[:2]
        x, y, w, h = cv2.boundingRect(contour)
        pad = max(16, int(max(w, h) * 0.9))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w_img, x + w + pad)
        y1 = min(h_img, y + h + pad)

        roi = gray[y0:y1, x0:x1]
        if roi.size == 0:
            return False, 0.0

        inner_mask = np.zeros(roi.shape, dtype=np.uint8)
        shifted = contour.copy()
        shifted[:, 0, 0] -= x0
        shifted[:, 0, 1] -= y0
        cv2.drawContours(inner_mask, [shifted], -1, 255, -1)

        ring_mask = cv2.dilate(inner_mask, np.ones((15, 15), np.uint8), iterations=1)
        ring_mask = cv2.subtract(ring_mask, inner_mask)

        inner_vals = roi[inner_mask > 0]
        ring_vals = roi[ring_mask > 0]
        if inner_vals.size == 0 or ring_vals.size == 0:
            return False, 0.0

        inner_mean = float(np.mean(inner_vals))
        ring_mean = float(np.mean(ring_vals))
        bright_ratio = float(np.mean(ring_vals >= ring_bright_min))
        contrast = ring_mean - inner_mean

        is_ball_patch = (
            (contrast >= contrast_min)
            and (ring_mean >= 135.0)
            and (bright_ratio >= 0.35)
        )
        return is_ball_patch, contrast

    def _find_ball_patches(self, blurred, t1, t2, ring_bright_min, contrast_min):
        """Finds dark hexagon/pentagon patches surrounded by bright white ball pixels."""
        _, m1 = cv2.threshold(blurred, t1, 255, cv2.THRESH_BINARY_INV)
        _, m2 = cv2.threshold(blurred, t2, 255, cv2.THRESH_BINARY_INV)
        m_adap = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
        )

        dark_mask = cv2.bitwise_or(m1, cv2.bitwise_and(m2, m_adap))
        kernel = np.ones((3, 3), np.uint8)
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        cnts, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        patches = []

        for c in cnts:
            area = cv2.contourArea(c)
            if not (70.0 <= area <= 3200.0):
                continue

            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 1e-5 else 0.0
            if solidity < 0.65:
                continue

            x, y, w, h = cv2.boundingRect(c)
            if w == 0 or h == 0:
                continue
            aspect = max(w, h) / float(min(w, h))
            if aspect > 2.8:
                continue

            moments = cv2.moments(c)
            if moments["m00"] == 0:
                continue
            px = moments["m10"] / moments["m00"]
            py = moments["m01"] / moments["m00"]

            valid_surround, contrast = self._has_bright_ball_surround(
                blurred, c, ring_bright_min, contrast_min
            )
            if not valid_surround:
                continue

            patches.append({
                "cx": px,
                "cy": py,
                "area": area,
                "contrast": contrast,
                "contour": c,
            })

        return patches, dark_mask

    def _circle_from_patches(self, cluster_patches):
        """Computes a circular outline (cx, cy, radius) from the tight ball-patch cluster."""
        centers = np.array([[p["cx"], p["cy"]] for p in cluster_patches], dtype=np.float32)
        med_x = float(np.median(centers[:, 0]))
        med_y = float(np.median(centers[:, 1]))

        tight = [
            p for p in cluster_patches
            if np.hypot(p["cx"] - med_x, p["cy"] - med_y) <= 80.0
        ]
        if not tight:
            tight = cluster_patches

        t_centers = np.array([[p["cx"], p["cy"]] for p in tight], dtype=np.float32)
        cx = float(np.mean(t_centers[:, 0]))
        cy = float(np.mean(t_centers[:, 1]))

        if len(tight) >= 2:
            max_spread = float(
                np.max(np.hypot(t_centers[:, 0] - cx, t_centers[:, 1] - cy))
            )
            radius = float(np.clip(max_spread * 1.85, 58.0, 105.0))
            return cx, cy, radius

        p = tight[0]
        _, _, w, h = cv2.boundingRect(p["contour"])
        patch_r = max(w, h) * 0.5
        radius = float(np.clip(patch_r * 2.7, 58.0, 98.0))
        return p["cx"], p["cy"], radius

    @staticmethod
    def _circle_contour(cx, cy, radius, num_pts=48):
        angles = np.linspace(0.0, 2.0 * np.pi, num_pts, endpoint=False)
        xs = np.round(cx + radius * np.cos(angles)).astype(np.int32)
        ys = np.round(cy + radius * np.sin(angles)).astype(np.int32)
        return np.stack([xs, ys], axis=1).reshape(-1, 1, 2)

    def detect(self, frame):
        p = self.params
        t1 = float(p["Dark T1"])
        t2 = float(p["Dark T2"])
        ring_bright_min = float(p["Ring Bright Min"])
        contrast_min = float(p["Contrast Min"])
        min_patches = int(p["Min Patches"])
        min_ref_match = int(p["Min Ref Match"])

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        patches, dark_mask = self._find_ball_patches(
            blurred, t1, t2, ring_bright_min, contrast_min
        )
        kps, des = self.orb.detectAndCompute(blurred, None)

        mask_vis = cv2.cvtColor(dark_mask, cv2.COLOR_GRAY2BGR)
        for patch in patches:
            cv2.drawContours(mask_vis, [patch["contour"]], -1, (0, 255, 0), 2)
        self.last_mask = mask_vis

        if not patches:
            return None

        matched_count = 0
        if self.ref_descriptors is not None and des is not None and len(des) >= 2:
            raw_matches = self.bf.knnMatch(self.ref_descriptors, des, k=2)
            for pair in raw_matches:
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                    matched_count += 1

        kp_pts = (
            np.array([kp.pt for kp in kps], dtype=np.float32)
            if kps
            else np.empty((0, 2), dtype=np.float32)
        )

        best_group = None
        best_score = -1.0

        for anchor in patches:
            ax, ay = anchor["cx"], anchor["cy"]
            group = [
                pt for pt in patches
                if np.hypot(pt["cx"] - ax, pt["cy"] - ay) <= 120.0
            ]
            near_kps = (
                int(np.sum(np.hypot(kp_pts[:, 0] - ax, kp_pts[:, 1] - ay) <= 85.0))
                if len(kp_pts) > 0
                else 0
            )

            # Require enough surrounded dark patches, or at least 1 patch backed by ref features
            if len(group) < min_patches and matched_count < min_ref_match:
                continue

            total_area = sum(pt["area"] for pt in group)
            avg_contrast = sum(pt["contrast"] for pt in group) / len(group)
            score = (
                len(group) * 1000.0
                + avg_contrast * 4.0
                + min(near_kps, 20) * 2.0
                + total_area * 0.02
            )
            if score > best_score:
                best_score = score
                best_group = (group, near_kps)

        if best_group is None:
            return None

        cluster_patches, near_kps = best_group
        raw_cx, raw_cy, raw_rad = self._circle_from_patches(cluster_patches)
        circle_cnt = self._circle_contour(raw_cx, raw_cy, raw_rad)

        rad_int = max(1, int(round(raw_rad)))
        bx = int(round(raw_cx - rad_int))
        by = int(round(raw_cy - rad_int))
        bbox = (bx, by, rad_int * 2, rad_int * 2)

        norm_score = min(1.0, max(0.25, best_score / 4000.0))
        return contour_to_detection(self.label, circle_cnt, norm_score)