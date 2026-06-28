from ArabicOcr import arabicocr
from picamera2 import Picamera2, Preview
import cv2
import os
import pandas as pd
import numpy as np
import threading
import queue
import sys
import termios
import tty
import time
import subprocess
os.environ["STANZA_RESOURCES_DIR"] = "/home/team_extreme/stanza_resources"

import stanza

_original_pipeline = stanza.Pipeline

def offline_pipeline(*args, **kwargs):
    kwargs["dir"] = "/home/team_extreme/stanza_resources"
    kwargs["download_method"] = None
    return _original_pipeline(*args, **kwargs)

stanza.Pipeline = offline_pipeline


# =========================================================
# RTL FIX
# =========================================================
import arabic_reshaper
from bidi.algorithm import get_display

# =========================================================
# FIX ARABIC RTL (FOR DISPLAY ONLY)
# =========================================================
def fix_arabic_text(text):

    reshaped_text = arabic_reshaper.reshape(text)

    bidi_text = get_display(reshaped_text)

    return bidi_text

# =========================================================
# PIPER TTS
# =========================================================
PIPER_PATH = "/home/team_extreme/piper/piper"

PIPER_MODEL = "/home/team_extreme/piper/ar_JO-kareem-medium.onnx"

# =========================================================
# SPEAK
# =========================================================
def speak(text):

    # IMPORTANT:
    # للعرض فقط
    print("🔊", fix_arabic_text(text))

    try:

        process1 = subprocess.Popen(
            [
                PIPER_PATH,
                "--model",
                PIPER_MODEL,
                "--output-raw",
                "--sample-rate",
                "22050"
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL
        )

        process2 = subprocess.Popen(
            [
                "pw-play",
                "--raw",
                "--rate",
                "22050",
                "--channels",
                "1",
                "--format",
                "s16",
                "-"
            ],
            stdin=process1.stdout,
            stderr=subprocess.DEVNULL
        )

        # IMPORTANT:
        # Piper يحتاج النص الطبيعي
        process1.stdin.write(
            text.encode("utf-8")
        )

        process1.stdin.close()

        process2.wait()

        process1.wait()

    except Exception as e:

        print(f"❌ TTS Error: {e}")

# =========================================================
# GET SINGLE KEY
# =========================================================
def getch():

    fd = sys.stdin.fileno()

    old = termios.tcgetattr(fd)

    try:

        tty.setraw(fd)

        ch = sys.stdin.read(1)

    finally:

        termios.tcsetattr(
            fd,
            termios.TCSADRAIN,
            old
        )

    return ch

# =========================================================
# OCR WORKER
# =========================================================
def ocr_worker(task_q, results_list):

    while True:

        item = task_q.get()

        if item is None:
            break

        image_path, out_path = item

        print(f"\n🧠 OCR Processing: {image_path}")

        try:

            # =================================================
            # LOAD IMAGE
            # =================================================
            img = cv2.imread(image_path)

            # =================================================
            # UPSCALE
            # =================================================
            img = cv2.resize(
                img,
                None,
                fx=2,
                fy=2,
                interpolation=cv2.INTER_CUBIC
            )

            # =================================================
            # GRAYSCALE
            # =================================================
            gray = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2GRAY
            )

            # =================================================
            # DENOISE
            # =================================================
            gray = cv2.bilateralFilter(
                gray,
                11,
                17,
                17
            )

            # =================================================
            # SHARPEN
            # =================================================
            kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])

            sharp = cv2.filter2D(
                gray,
                -1,
                kernel
            )

            # =================================================
            # TEMP OCR IMAGE
            # =================================================
            temp_path = "/home/team_extreme/Pictures/temp_ocr.jpg"

            cv2.imwrite(
                temp_path,
                sharp
            )

            # =================================================
            # OCR
            # =================================================
            results = arabicocr.arabic_ocr(
                temp_path,
                out_path
            )

            # =================================================
            # BUILD WORD OBJECTS
            # =================================================
            words = []

            for bbox, text, confidence in results:

                # skip weak OCR
                if confidence < 0.30:
                    continue

                # skip garbage
                if len(text.strip()) < 2:
                    continue

                xs = [p[0] for p in bbox]
                ys = [p[1] for p in bbox]

                x_min = min(xs)
                x_max = max(xs)

                y_min = min(ys)
                y_max = max(ys)

                center_y = (y_min + y_max) / 2

                words.append({

                    "text": text,

                    "bbox": bbox,

                    "confidence": confidence,

                    # RTL sorting
                    "x": x_max,

                    "center_y": center_y,

                    "y_min": y_min
                })

            # =================================================
            # SORT TOP -> DOWN
            # =================================================
            words = sorted(
                words,
                key=lambda w: w["center_y"]
            )

            # =================================================
            # GROUP INTO LINES
            # =================================================
            lines = []

            line_threshold = 35

            for word in words:

                added = False

                for line in lines:

                    avg_y = np.mean([
                        w["center_y"]
                        for w in line
                    ])

                    # same line
                    if abs(
                        word["center_y"] - avg_y
                    ) < line_threshold:

                        line.append(word)

                        added = True

                        break

                # new line
                if not added:

                    lines.append([word])

            # =================================================
            # SORT LINES TOP -> DOWN
            # =================================================
            lines = sorted(
                lines,
                key=lambda line: min(
                    w["y_min"]
                    for w in line
                )
            )

            # =================================================
            # BUILD FINAL TEXT
            # =================================================
            readable_text = ""

            for line in lines:

                # RIGHT -> LEFT
                line = sorted(
                    line,
                    key=lambda w: w["x"],
                    reverse=True
                )

                line_words = []

                for word in line:

                    text = word["text"]

                    line_words.append(text)

                    bbox = word["bbox"]

                    pts = np.array(
                        bbox,
                        dtype=np.int32
                    )

                    # draw rectangle
                    cv2.polylines(
                        img,
                        [pts],
                        True,
                        (0,255,0),
                        2
                    )

                    # draw text
                    x = pts[0][0]

                    y = pts[0][1]

                    cv2.putText(
                        img,
                        text,
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0,255,0),
                        2
                    )

                    # save results
                    results_list.append({

                        "Image": image_path,

                        "Text": text,

                        "Confidence": word["confidence"],

                        "Bounding Box": str(bbox)
                    })

                # merge line
                readable_text += (
                    " ".join(line_words) + "\n"
                )

            # =================================================
            # SAVE OCR IMAGE
            # =================================================
            cv2.imwrite(
                out_path,
                img
            )

            # =================================================
            # SAVE TEXT FILE
            # =================================================
            txt_path = (
                "/home/team_extreme/Pictures/ocr_text.txt"
            )

            with open(
                txt_path,
                "w",
                encoding="utf-8"
            ) as f:

                f.write(readable_text)

            # =================================================
            # PRINT FINAL TEXT
            # =================================================
            print("\n====================================")

            print("📄 FINAL OCR TEXT")

            print("====================================\n")

            # =================================================
            # PRINT RTL
            # =================================================
            for line in readable_text.splitlines():

                fixed_line = fix_arabic_text(line)

                print(fixed_line)

            # =================================================
            # SPEAK FULL TEXT
            # =================================================
            print("\n🔊 Reading Full Text...\n")

            speak(readable_text)

            print("\n====================================")

            print(f"\n✅ Text saved: {txt_path}")

            print(f"✅ OCR image saved: {out_path}")

        except Exception as e:

            print(f"❌ OCR Error: {e}")

        task_q.task_done()

# =========================================================
# CAMERA SETUP
# =========================================================
picam2 = Picamera2()

# preview config
preview_config = picam2.create_preview_configuration(
    main={
        "format": "XRGB8888",
        "size": (1080, 1920)
    }
)

# still config
still_config = picam2.create_still_configuration(
    main={
        "format": "RGB888",
        "size": (1080, 1920)
    }
)

# configure camera
picam2.configure(
    preview_config
)

# start camera
picam2.start()

cv2.namedWindow(
    "Camera Preview",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Camera Preview",
    1920,
    1080
)

# =========================================================
# CAMERA CONTROLS
# =========================================================
picam2.set_controls({

    "Sharpness": 2.0,

    "Contrast": 1.2,

    "Brightness": 0.1,

    "ExposureTime": 20000,

    "AnalogueGain": 2.0
})

# stabilize
time.sleep(2)

# =========================================================
# STORAGE
# =========================================================
image_folder = "/home/team_extreme/Pictures"

os.makedirs(
    image_folder,
    exist_ok=True
)

results_list = []

# =========================================================
# OCR THREAD
# =========================================================
task_q = queue.Queue()

worker = threading.Thread(
    target=ocr_worker,
    args=(task_q, results_list),
    daemon=True
)

worker.start()


# =========================================================
# AUTO CAPTURE AFTER 2 SECONDS
# =========================================================
print("\n======================================")
print("📷 Preview Running...")
print("======================================\n")

start_time = time.time()

while time.time() - start_time < 2:

    frame = picam2.capture_array()

    frame = cv2.rotate(
        frame,
        cv2.ROTATE_90_CLOCKWISE
    )

    preview = cv2.resize(
        frame,
        (1920, 1080)
    )

    cv2.imshow(
        "Camera Preview",
        preview
    )

    cv2.waitKey(1)

print("\n📸 Capturing image...")

try:

    picam2.switch_mode(still_config)

    time.sleep(1)

    frame = picam2.capture_array()
    frame = cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE)

    picam2.switch_mode(preview_config)

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.bilateralFilter(
        gray,
        11,
        17,
        17
    )

    gray = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    kernel = np.array([
        [0,-1,0],
        [-1,5,-1],
        [0,-1,0]
    ])

    sharp = cv2.filter2D(
        gray,
        -1,
        kernel
    )

    image_path = "/home/team_extreme/Pictures/capture.jpg"
    out_path = "/home/team_extreme/Pictures/ocr_output.jpg"

    cv2.imwrite(image_path, sharp)

    print(f"✅ Saved: {image_path}")

    task_q.put((image_path, out_path))

    task_q.join()

    print("\n🔚 OCR Finished - Exiting Program")

except Exception as e:

    print(f"❌ Capture Error: {e}")

# =========================================================
# CLEANUP
# =========================================================
task_q.put(None)

worker.join()

cv2.destroyAllWindows()

picam2.stop()

# =========================================================
# SAVE EXCEL
# =========================================================
df = pd.DataFrame(results_list)

if not df.empty:

    excel_path = "/home/team_extreme/Pictures/ocr_results.xlsx"

    df.to_excel(
        excel_path,
        index=False
    )

    print(f"\n📊 Results saved:")
    print(excel_path)

else:

    print("\n⚠️ No OCR results found")
