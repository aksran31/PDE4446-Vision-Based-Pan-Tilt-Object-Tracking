"""
tennisball.py - Object A detector (orange tennis/ping-pong ball).

Method (based on the lecturer's colour tracker, tidied up):
  1. Blur the frame to reduce noise.
  2. Convert BGR -> HSV.
  3. Threshold with cv2.inRange() using HSV trackbars.
  4. Clean the mask with opening and closing.
  5. Find contours and keep the largest one above a minimum area.
  6. Centre of the contour from image moments.

Keys:  q / Esc = quit,   m = print the current HSV values.
"""

import cv2
import numpy as np

# Camera settings
CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Starting HSV range (your tuned values - adjust with the trackbars)
DEFAULT_HSV = {
    "Low H": 9, "High H": 42,
    "Low S": 170, "High S": 255,
    "Low V": 199, "High V": 255,
}

MIN_AREA = 1500          # ignore blobs smaller than this (pixels^2)
KERNEL = np.ones((5, 5), np.uint8)

WINDOW_MASK = "Orange Detection Mask"
WINDOW_VIDEO = "Object A - Orange Ball"


def nothing(_):
    """Trackbar callback (not needed, we read the positions in the loop)."""
    pass


def create_trackbars():
    """Create the HSV trackbars in the mask window."""
    cv2.namedWindow(WINDOW_MASK)
    for name, value in DEFAULT_HSV.items():
        max_val = 179 if "H" in name else 255
        cv2.createTrackbar(name, WINDOW_MASK, value, max_val, nothing)


def read_hsv_range():
    """Read the trackbars and return (lower, upper) HSV arrays."""
    lower = np.array([
        cv2.getTrackbarPos("Low H", WINDOW_MASK),
        cv2.getTrackbarPos("Low S", WINDOW_MASK),
        cv2.getTrackbarPos("Low V", WINDOW_MASK),
    ])
    upper = np.array([
        cv2.getTrackbarPos("High H", WINDOW_MASK),
        cv2.getTrackbarPos("High S", WINDOW_MASK),
        cv2.getTrackbarPos("High V", WINDOW_MASK),
    ])
    return lower, upper


def detect_ball(frame, lower, upper):
    """
    Find the orange ball in a BGR frame.
    Returns (centre, contour, mask). centre and contour are None if not found.
    """
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)    # remove specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)   # fill small holes

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, mask

    contour = max(contours, key=cv2.contourArea)    # biggest orange blob
    if cv2.contourArea(contour) < MIN_AREA:
        return None, None, mask

    epsilon = 0.01 * cv2.arcLength(contour, True)
    smooth_contour = cv2.approxPolyDP(contour, epsilon, True)

    M = cv2.moments(smooth_contour)
    if M["m00"] == 0:
        return None, None, mask

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy), smooth_contour, mask


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    create_trackbars()
    print("Orange ball detection started. Q/Esc = quit, M = print HSV values.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read camera frame.")
            break

        lower, upper = read_hsv_range()
        centre, contour, mask = detect_ball(frame, lower, upper)

        if centre is not None:
            cx, cy = centre
            x, y, w, h = cv2.boundingRect(contour)
            cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1)
            cv2.putText(frame, f"Orange Ball: ({cx}, {cy})", (x, max(y - 10, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No ball detected", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow(WINDOW_VIDEO, frame)
        cv2.imshow(WINDOW_MASK, mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("m"):
            print("Lower:", lower, "Upper:", upper)
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()