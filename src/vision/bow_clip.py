from pathlib import Path
import cv2
import numpy as np

CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
BOW_REF_PATH = Path("models/bow_ref.png")

LOWER_PURPLE = np.array([125, 55, 40], dtype=np.uint8)
UPPER_PURPLE = np.array([168, 255, 230], dtype=np.uint8)


class PurpleBowDetector:
    def __init__(self, ref_path: Path = BOW_REF_PATH, smooth_alpha: float = 0.35):
        self.orb = cv2.ORB_create(nfeatures=300)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.ref_descriptors = None

        if ref_path.exists():
            ref_img = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
            if ref_img is not None:
                _, des = self.orb.detectAndCompute(cv2.GaussianBlur(ref_img, (3, 3), 0), None)
                self.ref_descriptors = des

        self.smooth_alpha = smooth_alpha
        self.smooth_cx: float | None = None
        self.smooth_cy: float | None = None
        self.smooth_bbox: tuple[float, float, float, float] | None = None

    def reset(self):
        self.smooth_cx = None
        self.smooth_cy = None
        self.smooth_bbox = None

    def _roi_feature_score(self, gray_roi: np.ndarray) -> tuple[int, int]:
        if gray_roi.size == 0:
            return 0, 0
        kps, des = self.orb.detectAndCompute(cv2.GaussianBlur(gray_roi, (3, 3), 0), None)
        kp_count = len(kps) if kps is not None else 0
        matches = 0
        if self.ref_descriptors is not None and des is not None and len(des) >= 2:
            for pair in self.bf.knnMatch(self.ref_descriptors, des, k=2):
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                    matches += 1
        return kp_count, matches

    def detect(self, frame: np.ndarray, min_area: float = 450.0, min_white_dots: int = 1):
        """Returns (found, cx, cy, bbox, smooth_cnt, info, mask)."""
        # Layer 2: Blur + deep purple HSV segmentation
        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

        purple_mask = cv2.inRange(hsv, LOWER_PURPLE, UPPER_PURPLE)
        kernel = np.ones((5, 5), np.uint8)
        purple_mask = cv2.morphologyEx(purple_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        purple_mask = cv2.morphologyEx(purple_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(purple_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        best_score = -1.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if h == 0:
                continue

            aspect = w / float(h)
            if aspect < 0.4 or aspect > 3.5:
                continue

            # Layer 3: White polka-dot blobs inside candidate region
            roi_hsv = hsv[max(0, y) : y + h, max(0, x) : x + w]
            white_mask = cv2.inRange(
                roi_hsv,
                np.array([0, 0, 170], dtype=np.uint8),
                np.array([180, 90, 255], dtype=np.uint8),
            )
            dot_cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_dots = sum(1 for dc in dot_cnts if 4.0 <= cv2.contourArea(dc) <= 0.25 * area)
            if valid_dots < min_white_dots:
                continue

            # Layer 1: ORB feature keypoints on bow fabric & dots
            roi_gray = gray[max(0, y) : y + h, max(0, x) : x + w]
            kp_count, feat_matches = self._roi_feature_score(roi_gray)

            moments = cv2.moments(cnt)
            if moments["m00"] == 0:
                continue

            raw_cx = moments["m10"] / moments["m00"]
            raw_cy = moments["m01"] / moments["m00"]

            epsilon = 0.012 * cv2.arcLength(cnt, True)
            smooth_cnt = cv2.approxPolyDP(cnt, epsilon, True)
            raw_bbox = cv2.boundingRect(smooth_cnt)

            score = area + valid_dots * 350.0 + kp_count * 8.0 + feat_matches * 250.0
            if score > best_score:
                best_score = score
                best = (raw_cx, raw_cy, raw_bbox, smooth_cnt, valid_dots, kp_count, feat_matches)

        if best is None:
            self.reset()
            return False, None, None, None, None, {}, purple_mask

        raw_cx, raw_cy, raw_bbox, smooth_cnt, valid_dots, kp_count, feat_matches = best

        if self.smooth_cx is None or self.smooth_cy is None:
            self.smooth_cx, self.smooth_cy = raw_cx, raw_cy
            self.smooth_bbox = tuple(float(v) for v in raw_bbox)
        else:
            a = self.smooth_alpha
            self.smooth_cx = a * raw_cx + (1.0 - a) * self.smooth_cx
            self.smooth_cy = a * raw_cy + (1.0 - a) * self.smooth_cy
            self.smooth_bbox = tuple(
                a * float(raw_bbox[i]) + (1.0 - a) * self.smooth_bbox[i] for i in range(4)
            )

        cx = int(round(self.smooth_cx))
        cy = int(round(self.smooth_cy))
        bbox = tuple(int(round(v)) for v in self.smooth_bbox)

        return (
            True,
            cx,
            cy,
            bbox,
            smooth_cnt,
            {"dots": valid_dots, "kps": kp_count, "matches": feat_matches},
            purple_mask,
        )


def main():
    
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {CAMERA_INDEX}.")
        return

    detector = PurpleBowDetector()
    print("Object C (Purple Bow Clip) detection started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read camera frame.")
            break

        h_frame, w_frame = frame.shape[:2]
        center_x, center_y = w_frame // 2, h_frame // 2

        found, cx, cy, bbox, smooth_cnt, info, mask = detector.detect(frame)
        cv2.drawMarker(frame, (center_x, center_y), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)

        if found:
            x, y, w, h = bbox
            cv2.drawContours(frame, [smooth_cnt], -1, (255, 0, 255), 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 0, 200), 2)
            cv2.circle(frame, (cx, cy), 6, (0, 255, 255), -1)
            cv2.line(frame, (center_x, center_y), (cx, cy), (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"Bow Clip ({cx}, {cy}) dots:{info['dots']} kps:{info['kps']}",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                2,
            )

        cv2.imshow("Object C - Purple Bow Clip", frame)
        cv2.imshow("Purple Mask", mask)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()