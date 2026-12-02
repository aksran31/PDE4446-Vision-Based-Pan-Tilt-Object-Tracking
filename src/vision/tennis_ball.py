import cv2
import numpy as np

CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Tune these HSV bounds to your lighting and orange ball
LOWER_ORANGE = np.array([5, 120, 110], dtype=np.uint8)
UPPER_ORANGE = np.array([25, 255, 255], dtype=np.uint8)


def detect_orange_ball(frame: np.ndarray, min_area: float = 400.0, min_circularity: float = 0.65):
    """Detects a distinct orange ball and returns (found, cx, cy, bbox, smooth_contour, mask)."""
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_ORANGE, UPPER_ORANGE)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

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

        moments = cv2.moments(cnt)
        if moments["m00"] == 0:
            continue

        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])

        epsilon = 0.01 * perimeter
        smooth_cnt = cv2.approxPolyDP(cnt, epsilon, True)
        bbox = cv2.boundingRect(smooth_cnt)

        score = area * circularity
        if score > best_score:
            best_score = score
            best_candidate = (True, cx, cy, bbox, smooth_cnt)

    if best_candidate is None:
        return False, None, None, None, None, mask

    found, cx, cy, bbox, smooth_cnt = best_candidate
    return found, cx, cy, bbox, smooth_cnt, mask


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {CAMERA_INDEX}.")
        return

    print("Object A (Orange Ball) detection started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read camera frame.")
            break

        h_frame, w_frame = frame.shape[:2]
        center_x, center_y = w_frame // 2, h_frame // 2

        found, cx, cy, bbox, smooth_cnt, mask = detect_orange_ball(frame)

        # Draw frame centre reference
        cv2.drawMarker(frame, (center_x, center_y), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)

        if found:
            x, y, w, h = bbox
            cv2.drawContours(frame, [smooth_cnt], -1, (0, 255, 0), 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 1)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.line(frame, (center_x, center_y), (cx, cy), (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"Orange Ball ({cx}, {cy})",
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