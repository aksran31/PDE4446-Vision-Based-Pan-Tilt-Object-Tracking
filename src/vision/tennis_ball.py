import cv2
import numpy as np

CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

LOWER_ORANGE = np.array([5, 120, 110], dtype=np.uint8)
UPPER_ORANGE = np.array([25, 255, 255], dtype=np.uint8)


class OrangeBallDetector:
    def __init__(self, smooth_alpha: float = 0.35):
        # Lower alpha = smoother, less jittery center/box (0.25 - 0.45 works well)
        self.smooth_alpha = smooth_alpha
        self.smooth_cx: float | None = None
        self.smooth_cy: float | None = None
        self.smooth_bbox: tuple[float, float, float, float] | None = None
        self.orb = cv2.ORB_create(nfeatures=150)

    def reset(self):
        self.smooth_cx = None
        self.smooth_cy = None
        self.smooth_bbox = None

    def detect(
        self,
        frame: np.ndarray,
        min_area: float = 400.0,
        min_circularity: float = 0.65,
    ):
        """Returns (found, cx, cy, bbox, smooth_contour, info, mask)."""
        # Layer 1: Blur + HSV segmentation
        blurred = cv2.GaussianBlur(frame, (9, 9), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_ORANGE, UPPER_ORANGE)

        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Layer 2: Circular contour & hull geometry check
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_candidate = None
        best_score = -1.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            perimeter = cv2.arcLength(cnt, True)
            if perimeter <= 1e-5:
                continue

            circularity = 4.0 * np.pi * area / (perimeter * perimeter)
            if circularity < min_circularity:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 1e-5 else 0.0
            if solidity < 0.85:
                continue

            moments = cv2.moments(cnt)
            if moments["m00"] == 0:
                continue

            raw_cx = moments["m10"] / moments["m00"]
            raw_cy = moments["m01"] / moments["m00"]

            epsilon = 0.015 * perimeter
            smooth_cnt = cv2.approxPolyDP(cnt, epsilon, True)
            raw_bbox = cv2.boundingRect(smooth_cnt)

            # Layer 3: Surface texture / keypoint consistency inside candidate
            gray_roi = cv2.cvtColor(
                frame[
                    max(0, raw_bbox[1]) : raw_bbox[1] + raw_bbox[3],
                    max(0, raw_bbox[0]) : raw_bbox[0] + raw_bbox[2],
                ],
                cv2.COLOR_BGR2GRAY,
            )
            kps = self.orb.detect(gray_roi, None) if gray_roi.size > 0 else []
            kp_count = len(kps) if kps is not None else 0

            score = area * circularity * solidity + kp_count * 2.0
            if score > best_score:
                best_score = score
                best_candidate = (raw_cx, raw_cy, raw_bbox, smooth_cnt, circularity, kp_count)

        if best_candidate is None:
            self.reset()
            return False, None, None, None, None, {}, mask

        raw_cx, raw_cy, raw_bbox, smooth_cnt, circularity, kp_count = best_candidate

        # Temporal smoothing on center & bounding box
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
            {"circularity": circularity, "kps": kp_count},
            mask,
        )


def main():
   
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {CAMERA_INDEX}.")
        return

    detector = OrangeBallDetector(smooth_alpha=0.35)
    print("Object A (Orange Ball) detection started. Press 'q' to quit.")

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
            cv2.drawContours(frame, [smooth_cnt], -1, (0, 255, 0), 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1)
            cv2.line(frame, (center_x, center_y), (cx, cy), (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"Orange Ball ({cx}, {cy}) circ:{info['circularity']:.2f}",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Object A - Orange Ball", frame)
        cv2.imshow("Orange Mask", mask)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()