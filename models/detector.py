import cv2
import time
import subprocess
from ultralytics import YOLO
import numpy as np
import sys
import os
os.environ["STANZA_RESOURCES_DIR"] = "/home/team_extreme/stanza_resources"

import stanza

# إجبار Stanza على العمل أوفلاين
_original_pipeline = stanza.Pipeline

def offline_pipeline(*args, **kwargs):
    kwargs["dir"] = "/home/team_extreme/stanza_resources"
    kwargs["download_method"] = None
    return _original_pipeline(*args, **kwargs)

stanza.Pipeline = offline_pipeline


model = YOLO("/home/team_extreme/models/yolo11m.pt")

def get_direction(x_center, frame_width):
    if x_center < frame_width * 0.33:
        return "على اليسار"
    elif x_center > frame_width * 0.66:
        return "على اليمين"
    return "امامك"

def detect_object(target_name):

    print("Starting camera preview...")

    cap_cmd = [
        "rpicam-vid",
        "--nopreview",
        "--width", "1920",
        "--height", "1080",
        "--framerate", "30",
        "--codec", "yuv420",
        "-t", "10000",
        "-o", "-"
    ]

    proc = subprocess.Popen(
        cap_cmd,
        stdout=subprocess.PIPE,
        bufsize=10**8
    )

    WIDTH = 1920
    HEIGHT = 1080
    size = WIDTH * HEIGHT * 3 // 2

    start_time = time.time()

    while time.time() - start_time < 10:

        raw = proc.stdout.read(size)

        if len(raw) != size:
            break

        yuv = np.frombuffer(raw, dtype=np.uint8).reshape(
            (HEIGHT * 3 // 2, WIDTH)
        )

        frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        screen_w = 1920
        screen_h = 1080

        h, w = frame.shape[:2]
        scale = min(screen_w / w, screen_h / h)

        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(frame, (new_w, new_h))

        canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)

        x = (screen_w - new_w) // 2
        y = (screen_h - new_h) // 2

        canvas[y:y+new_h, x:x+new_w] = resized

        cv2.imshow("Environment Preview", canvas)
        cv2.waitKey(1)

    proc.terminate()
    cv2.destroyAllWindows()

    subprocess.run([
        "rpicam-still",
        "--nopreview",
        "--width", "1080",
        "--height", "1920",
        "-o", "target.jpg"
    ])

    img = cv2.imread("target.jpg")

    if img is None:
        print("RESULT:NOT_FOUND")
        return

    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    results = model(img, conf=0.25, verbose=False)

    best = None

    for r in results:
        for box in r.boxes:

            label = model.names[int(box.cls[0])].lower()

            if label != target_name.lower():
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x_center = (x1 + x2) / 2

            if best is None or conf > best["conf"]:
                best = {
                    "conf": conf,
                    "x_center": x_center
                }

    if best:
        direction = get_direction(
            best["x_center"],
            img.shape[1]
        )

        print(f"RESULT:FOUND:{target_name}:{direction}")
    else:
        print(f"RESULT:NOT_FOUND:{target_name}")


if __name__ == "__main__":

    target = "person"

    if len(sys.argv) > 1:
        target = sys.argv[1]

    detect_object(target)
