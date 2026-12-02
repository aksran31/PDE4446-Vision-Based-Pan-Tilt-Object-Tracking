from pathlib import Path
import cv2
import numpy as np

CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
REF_IMAGE_PATH = Path("models/football_ref.png")


class FootballDetector:
    def __init__(self, ref_path: Path = REF_IMAGE_PATH, smooth_alpha: float = 0.20):
        self.orb = cv2.ORB_create(nfeatures=400, scaleFactor=1.2, nlevels=6)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.ref_descriptors = None

        if ref_path.exists():
            ref_img = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
            if ref_img is not None and ref_img.size > 0:
                _, des = self.orb.detectAndCompute(cv2.GaussianBlur(ref_img, (3, 3), 0), None)
                self.ref_descriptors = des

        self.smooth_alpha = smooth_alpha
        self.smooth_center: tuple[float, float] | None = None
        self.smooth_radius: float | None = None

    def reset(self):
        self.smooth_center = None
        self.smooth_radius = None

    def _has_bright_ball_surround(self, gray: np.ndarray, contour: np.ndarray) -> tuple[bool, float]:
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
        bright_ratio = float(np.mean(ring_vals >= 145))
        contrast = ring_mean - inner_mean

        is_ball_patch = (contrast >= 45.0) and (ring_mean >= 135.0) and (bright_ratio >= 0.35)
        return is_ball_patch, contrast

    def _find_ball_patches(self, gray: np.ndarray):
        """Finds dark hexagon/pentagon patches surrounded by bright white ball pixels."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        _, m1 = cv2.threshold(blurred, 95, 255, cv2.THRESH_BINARY_INV)
        _, m2 = cv2.threshold(blurred, 120, 255, cv2.THRESH_BINARY_INV)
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

            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            px = M["m10"] / M["m00"]
            py = M["m01"] / M["m00"]

            valid_surround, contrast = self._has_bright_ball_surround(blurred, c)
            if not valid_surround:
                continue

            patches.append({
                "cx": px,
                "cy": py,
                "area": area,
                "contrast": contrast,
                "contour": c,
                "pts": c[:, 0, :].astype(np.float32),
            })

        return patches

    def _circle_from_patches(self, cluster_patches):
        """Computes a steady circular boundary from the tight ball-patch cluster."""
        centers = np.array([[p["cx"], p["cy"]] for p in cluster_patches], dtype=np.float32)
        med_x = float(np.median(centers[:, 0]))
        med_y = float(np.median(centers[:, 1]))

        tight = [p for p in cluster_patches if np.hypot(p["cx"] - med_x, p["cy"] - med_y) <= 80.0]
        if not tight:
            tight = cluster_patches

        t_centers = np.array([[p["cx"], p["cy"]] for p in tight], dtype=np.float32)
        cx = float(np.mean(t_centers[:, 0]))
        cy = float(np.mean(t_centers[:, 1]))

        if len(tight) >= 2:
            max_spread = float(np.max(np.hypot(t_centers[:, 0] - cx, t_centers[:, 1] - cy)))
            radius = float(np.clip(max_spread * 1.85, 58.0, 105.0))
            return cx, cy, radius

        p = tight[0]
        _, _, w, h = cv2.boundingRect(p["contour"])
        patch_r = max(w, h) * 0.5
        radius = float(np.clip(patch_r * 2.7, 58.0, 98.0))
        return p["cx"], p["cy"], radius

    def detect(self, frame: np.ndarray):
        """Returns (found, cx, cy, bbox, outline_circle, info, debug_vis)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        patches = self._find_ball_patches(gray)
        kps, des = self.orb.detectAndCompute(blurred, None)
        debug_vis = cv2.drawKeypoints(
            blurred, kps or [], None, color=(0, 255, 255), flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT
        )

        for p in patches:
            cv2.drawContours(debug_vis, [p["contour"]], -1, (0, 255, 0), 2)
            cv2.circle(debug_vis, (int(p["cx"]), int(p["cy"])), 4, (0, 255, 0), -1)

        if not patches:
            self.reset()
            return False, None, None, None, None, {}, debug_vis

        matched_count = 0
        if self.ref_descriptors is not None and des is not None and len(des) >= 2:
            raw_matches = self.bf.knnMatch(self.ref_descriptors, des, k=2)
            for pair in raw_matches:
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                    matched_count += 1

        kp_pts = np.array([kp.pt for kp in kps], dtype=np.float32) if kps else np.empty((0, 2), dtype=np.float32)

        best_group = None
        best_score = -1.0

        for anchor in patches:
            ax, ay = anchor["cx"], anchor["cy"]
            group = [p for p in patches if np.hypot(p["cx"] - ax, p["cy"] - ay) <= 120.0]
            near_kps = (
                int(np.sum(np.hypot(kp_pts[:, 0] - ax, kp_pts[:, 1] - ay) <= 85.0))
                if len(kp_pts) > 0
                else 0
            )

            # Strict check: need >= 2 ball patches, or 1 ball patch with >= 8 ref matches
            if len(group) < 2 and matched_count < 8:
                continue

            total_area = sum(p["area"] for p in group)
            avg_contrast = sum(p["contrast"] for p in group) / len(group)
            score = len(group) * 1000.0 + avg_contrast * 4.0 + min(near_kps, 20) * 2.0 + total_area * 0.02
            if score > best_score:
                best_score = score
                best_group = (group, near_kps)

        if best_group is None:
            self.reset()
            return False, None, None, None, None, {}, debug_vis

        cluster_patches, near_kps = best_group
        raw_cx, raw_cy, raw_rad = self._circle_from_patches(cluster_patches)

        if self.smooth_center is None or self.smooth_radius is None:
            self.smooth_center = (raw_cx, raw_cy)
            self.smooth_radius = raw_rad
        else:
            # Small deadband stops micro-jitter when the ball is held still
            if np.hypot(raw_cx - self.smooth_center[0], raw_cy - self.smooth_center[1]) > 2.0:
                a = self.smooth_alpha
                self.smooth_center = (
                    a * raw_cx + (1.0 - a) * self.smooth_center[0],
                    a * raw_cy + (1.0 - a) * self.smooth_center[1],
                )
            if abs(raw_rad - self.smooth_radius) > 2.5:
                a = self.smooth_alpha
                self.smooth_radius = a * raw_rad + (1.0 - a) * self.smooth_radius

        cx = int(round(self.smooth_center[0]))
        cy = int(round(self.smooth_center[1]))
        rad = int(round(self.smooth_radius))
        bbox = (cx - rad, cy - rad, rad * 2, rad * 2)
        outline = (cx, cy, rad)

        info = {
            "patches": len(cluster_patches),
            "kps": near_kps,
            "matches": matched_count,
        }
        return True, cx, cy, bbox, outline, info, debug_vis


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {CAMERA_INDEX}.")
        return

    detector = FootballDetector()
    print("Object B (Football) detection started. Press 's' to save ref, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read camera frame.")
            break

        h_frame, w_frame = frame.shape[:2]
        center_x, center_y = w_frame // 2, h_frame // 2

        found, cx, cy, bbox, outline, info, kp_vis = detector.detect(frame)
        cv2.drawMarker(frame, (center_x, center_y), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)

        if found and outline is not None:
            ox, oy, orad = outline
            x, y, w, h = bbox
            cv2.circle(frame, (ox, oy), orad, (255, 165, 0), 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 1)
            cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1)
            cv2.line(frame, (center_x, center_y), (cx, cy), (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"Football ({cx}, {cy}) p:{info['patches']} kps:{info['kps']}",
                (max(10, x), max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 165, 0),
                2,
            )

        cv2.imshow("Object B - Football", frame)
        cv2.imshow("Football Features & Patches", kp_vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            Path("models").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(REF_IMAGE_PATH), frame)
            print(f"Saved reference image to {REF_IMAGE_PATH}.")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()