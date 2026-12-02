from pathlib import Path
import cv2
import numpy as np

CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
REF_IMAGE_PATH = Path("models/football_ref.png")


class FootballDetector:
    def __init__(self, ref_path: Path = REF_IMAGE_PATH):
        self.orb = cv2.ORB_create(nfeatures=400)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.ref_descriptors = None

        if ref_path.exists():
            ref_img = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
            if ref_img is not None:
                ref_blur = cv2.GaussianBlur(ref_img, (3, 3), 0)
                _, des = self.orb.detectAndCompute(ref_blur, None)
                self.ref_descriptors = des

    def _feature_score(self, gray_roi: np.ndarray) -> tuple[int, int]:
        """Returns (keypoint_count, good_match_count) inside the candidate ROI."""
        if gray_roi.size == 0:
            return 0, 0
        blur_roi = cv2.GaussianBlur(gray_roi, (3, 3), 0)
        kps, des = self.orb.detectAndCompute(blur_roi, None)
        kp_count = len(kps) if kps is not None else 0

        good_matches = 0
        if self.ref_descriptors is not None and des is not None and len(des) >= 2:
            raw_matches = self.bf.knnMatch(self.ref_descriptors, des, k=2)
            for pair in raw_matches:
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                    good_matches += 1

        return kp_count, good_matches

    def detect(self, frame: np.ndarray, min_area: float = 1200.0):
        """Returns (found, cx, cy, bbox, info_dict, debug_mask)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

        # Adaptive threshold helps pick out black/white panels under uneven lighting
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5
        )
        kernel = np.ones((5, 5), np.uint8)
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        best_score = -1.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            peri = cv2.arcLength(cnt, True)
            if peri <= 1e-5:
                continue

            circularity = 4.0 * np.pi * area / (peri * peri)
            if circularity < 0.55:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / float(h) if h > 0 else 0.0
            if not (0.7 <= aspect <= 1.35):
                continue

            roi_gray = gray[max(0, y) : y + h, max(0, x) : x + w]
            kp_count, good_matches = self._feature_score(roi_gray)

            # Require enough pattern features (hexagons/contrast edges) to avoid plain walls/circles
            if kp_count < 12 and good_matches < 6:
                continue

            moments = cv2.moments(cnt)
            if moments["m00"] == 0:
                continue

            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])

            score = area * circularity + (good_matches * 400.0) + (kp_count * 15.0)
            if score > best_score:
                best_score = score
                best = (
                    True,
                    cx,
                    cy,
                    (x, y, w, h),
                    {"area": area, "circularity": circularity, "kps": kp_count, "matches": good_matches},
                )

        if best is None:
            return False, None, None, None, {}, closed

        found, cx, cy, bbox, info = best
        return found, cx, cy, bbox, info, closed


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {CAMERA_INDEX}.")
        return

    detector = FootballDetector()
    print("Object B (Football) detection started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read camera frame.")
            break

        h_frame, w_frame = frame.shape[:2]
        center_x, center_y = w_frame // 2, h_frame // 2

        found, cx, cy, bbox, info, mask = detector.detect(frame)
        cv2.drawMarker(frame, (center_x, center_y), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)

        if found:
            x, y, w, h = bbox
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 165, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.line(frame, (center_x, center_y), (cx, cy), (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"Football ({cx}, {cy}) kp:{info['kps']} m:{info['matches']}",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 165, 0),
                2,
            )

        cv2.imshow("Object B - Football", frame)
        cv2.imshow("Football Threshold Mask", mask)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()