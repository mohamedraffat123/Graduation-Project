import cv2
import time
import subprocess
import threading
import numpy as np
from queue import Queue
from ultralytics import YOLO
import argostranslate.translate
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


import RPi.GPIO as GPIO

BUTTON_PIN = 17

GPIO.setmode(GPIO.BCM)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)

# ===================== ARGOS TRANSLATE =====================
installed_languages = argostranslate.translate.get_installed_languages()
from_lang = next(filter(lambda x: x.code == "en", installed_languages))
to_lang = next(filter(lambda x: x.code == "ar", installed_languages))
translation = from_lang.get_translation(to_lang)

def translate_to_arabic(text):
    return translation.translate(text)


# ===================== SPEECH SYSTEM (PIPER SAFE) =====================
speech_queue = Queue()
speaking = False

def speech_worker():
    global speaking
    while True:
        text = speech_queue.get()
        if text is None:
            break

        speaking = True

        command = (
                f'echo "{text}" | '
                f'/home/team_extreme/piper/piper '
                f'--model /home/team_extreme/piper/ar_JO-kareem-medium.onnx '
                f'--length-scale 1.0 '
                f'--output-raw --sample-rate 22050 | '
                f'pw-play --raw --rate 22050 --channels 1 --format s16 -')

        subprocess.run(command, shell=True)

        speaking = False
        speech_queue.task_done()

threading.Thread(target=speech_worker, daemon=True).start()

def speak(text):
    if not speaking:
        speech_queue.put(text)


# ===================== HELPER FUNCTIONS =====================
def get_distance(h, frame_h):
    if h == 0:
        return 0.0
    return round(0.8 / (h / frame_h), 1)

def get_position_text(cx, width):

    if cx < width * 0.33:
        return "to your left"

    elif cx > width * 0.66:
        return "to your right"

    else:
        return "in front of you"


# ===================== LOAD MODEL =====================
model = YOLO("/home/team_extreme/models/yolo11n.pt")  # faster on Raspberry Pi 5

# ===================== CAMERA PIPE (RPi 5) =====================
WIDTH, HEIGHT = 1920, 1080

cmd = [
    "rpicam-vid",
    "--nopreview",
    "--width", str(WIDTH),
    "--height", str(HEIGHT),
    "--framerate", "30",
    "--codec", "yuv420",
    "-t", "0",
    "-o", "-"
]

proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**8)

def read_frame():
    size = WIDTH * HEIGHT * 3 // 2
    raw = proc.stdout.read(size)
    if len(raw) != size:
        return None
    yuv = np.frombuffer(raw, dtype=np.uint8).reshape((HEIGHT*3//2, WIDTH))
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)


# ===================== CAMERA THREAD =====================
latest_frame = None

def camera_worker():
    global latest_frame
    while True:
        frame = read_frame()
        if frame is not None:
            latest_frame = frame

threading.Thread(target=camera_worker, daemon=True).start()


# ===================== MAIN LOOP =====================
print("System Ready")
speak("النظام جاهز")

last_warning_time = 0
frame_count = 0

while True:

    if latest_frame is None:
        time.sleep(0.005)
        continue

    frame = latest_frame.copy()

    frame = cv2.rotate(
        frame,
        cv2.ROTATE_90_CLOCKWISE
    )
    
    # ===================== BUTTON TO NLP =====================
    if GPIO.input(BUTTON_PIN) == GPIO.LOW:

        print("Button pressed -> NLP")

        proc.terminate()
        proc.wait()

        speech_queue.put(None)

        time.sleep(1)

        cv2.destroyAllWindows()
        GPIO.cleanup()

        exit(0)

    small = cv2.resize(frame, (720, 1280))
    frame_count += 1

    # Run detection every 6 frames (better FPS)
    if frame_count % 4 == 0:

        results = model(small, imgsz=256, verbose=False)

        closest_dist = 99
        closest_label = ""

        for r in results:
            for box in r.boxes:

                if float(box.conf[0]) < 0.45:
                    continue

                cls = int(box.cls[0])
                name = model.names[cls]

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w, h = x2 - x1, y2 - y1
                cx = x1 + w // 2

                dist = get_distance(h, small.shape[0])

                if dist < closest_dist:
                    closest_dist = dist
                    pos = get_position_text(cx, small.shape[1])
                    closest_label = f"{name} {pos}"

        # Speak warning if object is close
        if closest_dist <= 1.0:
            if time.time() - last_warning_time > 4:

                english_text = f"There is a {closest_label}"

                print("EN:", english_text)

                arabic_text = translate_to_arabic(english_text)

                print("AR:", arabic_text)

                speak(arabic_text)

                last_warning_time = time.time()

    cv2.imshow("Smart Glasses", small)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ===================== CLEANUP =====================
proc.terminate()
speech_queue.put(None)
cv2.destroyAllWindows()
