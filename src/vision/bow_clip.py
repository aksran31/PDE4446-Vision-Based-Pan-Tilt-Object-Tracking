import cv2
import numpy as np

CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Deep purple in OpenCV HSV (H: 0..179): tune V/S if fabric looks darker or muted
LOWER_PURPLE = np.array([125, 55, 40], dtype=np.uint8)
UPPER_PURPLE = np.array([168, 255, 230], dtype=np.uint8)


def detect_purple_bow(frame: np.ndarray, min_area: float = 500.0, min_white_dots: int = 1):
    """Detects a deep purple bow with white polka dots and returns (found, cx, cy, bbox, smooth_cnt, info, mask)."""
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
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
        # Bow silhouette tends to be wider or angled rather than a tiny pinpoint, but allow rotation
        if aspect < 0.45 or aspect > 3.2:
            continue

        # Look for white polka dots inside the bounding box
        roi_hsv = hsv[max(0, y) : y + h, max(0, x) : x + w]
        white_mask = cv2.inRange(
            roi_hsv,
            np.array([0, 0, 175], dtype=np.uint8),
            np.array([180, 85, 255], dtype=np.uint8),
        )
        dot_contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_dots = 0
        for d_cnt in dot_contours:
            d_area = cv2.contourArea(d_cnt)
            if 4.0 <= d_area <= 0.20 * area:
                valid_dots += 1

        if valid_dots < min_white_dots:
            continue

        moments = cv2.moments(cnt)
        if moments["m00"] == 0:
            continue

        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])

        epsilon = 0.012 * cv2.arcLength(cnt, True)
        smooth_cnt = cv2.approxPolyDP(cnt, epsilon, True)
        smooth_bbox = cv2.boundingRect(smooth_cnt)

        score = area + (valid_dots * 350.0)
        if score > best_score:
            best_score = score
            best = (
                True,
                cx,
                cy,
                smooth_bbox,
                smooth_cnt,
                {"area": area, "dots": valid_dots, "aspect": aspect},
            )

    if best is None:
        return False, None, None, None, None, {}, purple_mask

    found, cx, cy, bbox, smooth_cnt, info = best
    return found, cx, cy, bbox, smooth_cnt, info, purple_mask


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {CAMERA_INDEX}.")
        return

    print("Object C (Purple Bow Clip) detection started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read camera frame.")
            break

        h_frame, w_frame = frame.shape[:2]
        center_x, center_y = w_frame // 2, h_frame // 2

        found, cx, cy, bbox, smooth_cnt, info, mask = detect_purple_bow(frame)
        cv2.drawMarker(frame, (center_x, center_y), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)

        if found:
            x, y, w, h = bbox
            cv2.drawContours(frame, [smooth_cnt], -1, (255, 0, 255), 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 0, 200), 1)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)
            cv2.line(frame, (center_x, center_y), (cx, cy), (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"Bow Clip ({cx}, {cy}) dots:{info['dots']}",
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