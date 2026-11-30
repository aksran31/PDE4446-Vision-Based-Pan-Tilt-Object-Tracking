
import cv2

CAMERA_INDEX = 1

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print(f"Could not open camera {CAMERA_INDEX}")
    raise SystemExit

print("Camera preview started. Press Q to close.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not capture frame.")
        break

    cv2.imshow(f"Camera {CAMERA_INDEX}", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
