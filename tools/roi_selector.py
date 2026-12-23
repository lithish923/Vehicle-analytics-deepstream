import cv2
import time
import os
import sys
from pathlib import Path

# Ensure project root is importable when run as `python tools/roi_selector.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config

# Force RTSP TCP (stable for Hikvision)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

RTSP_URL = sys.argv[1] if len(sys.argv) > 1 else config.ROI_VIDEO_SOURCE

DISPLAY_WIDTH = 1920
DISPLAY_HEIGHT = 1080

# Open RTSP stream
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("❌ Failed to open RTSP stream")
    exit()

print("⏳ Stabilizing stream...")

frame = None
start = time.time()

# Wait for stable frame
while time.time() - start < 5:
    ret, f = cap.read()
    if ret and f is not None and f.size > 0:
        frame = f

cap.release()

if frame is None:
    print("❌ Failed to capture frame")
    exit()

frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
base_frame = frame.copy()

points = []


# ---------------- Mouse Click ----------------
def click_event(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(points) >= 4:
            print("⚠️ Maximum points reached")
            return

        points.append((x, y))
        print(f"Point {len(points)}: ({x},{y})")

        redraw()


# ---------------- Redraw ----------------
def redraw():

    display = base_frame.copy()

    for i, p in enumerate(points):

        cv2.circle(display, p, 6, (0,255,0), -1)

        # Draw IN line
        if i == 1:
            cv2.line(display, points[0], points[1], (255,0,0), 3)
            cv2.putText(display, "IN", points[0], cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

        # Draw OUT line
        if i == 3:
            cv2.line(display, points[2], points[3], (0,0,255), 3)
            cv2.putText(display, "OUT", points[2], cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Frame", display)


print("\nInstructions")
print("Click 2 points for IN line")
print("Click 2 points for OUT line")
print("Press 'z' to undo")
print("Press 'q' to finish\n")

cv2.namedWindow("Frame", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Frame", DISPLAY_WIDTH, DISPLAY_HEIGHT)
cv2.setMouseCallback("Frame", click_event)

redraw()

# ---------------- Key Loop ----------------
while True:

    key = cv2.waitKey(1) & 0xFF

    if key == ord('z'):
        if points:
            points.pop()
            redraw()

    if key == ord('q'):
        break

cv2.destroyAllWindows()


# ---------------- Output ----------------
if len(points) == 4:

    in_line = ";".join(str(x) for point in points[:2] for x in point)
    out_line = ";".join(str(x) for point in points[2:4] for x in point)

    print("\nCopy this to configs/config_nvdsanalytics.txt (or update LINE_CONFIGS in src/config.py)\n")

    print("[line-crossing-stream-0]")
    print("enable=1")
    print(f"line-crossing-IN={in_line}")
    print(f"line-crossing-OUT={out_line}")
    print("class-id=2;3;5;7")
    print("extended=0")
    print("mode=balanced")

else:
    print("\n⚠️ You must click exactly 4 points.")