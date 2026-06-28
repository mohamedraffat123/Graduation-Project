import cv2
import time
import subprocess
from ultralytics import YOLO
import argostranslate.translate
import os
import numpy as np


os.environ["STANZA_RESOURCES_DIR"] = "/home/team_extreme/stanza_resources"

import stanza

# إجبار Stanza على العمل أوفلاين
_original_pipeline = stanza.Pipeline

def offline_pipeline(*args, **kwargs):
    kwargs["dir"] = "/home/team_extreme/stanza_resources"
    kwargs["download_method"] = None
    return _original_pipeline(*args, **kwargs)

stanza.Pipeline = offline_pipeline


# Disable GPU warnings (optional)
os.environ["ORT_DISABLE_GPU"] = "1"


class SnapshotDetection:

    def __init__(self):

        self.WIDTH = 1080
        self.HEIGHT = 1920

        print("[*] Loading YOLO11m...")
        self.model = YOLO("/home/team_extreme/models/yolo11m.pt")

        # -------- Load Argos Translation --------
        installed_languages = argostranslate.translate.get_installed_languages()

        self.from_lang = next(lang for lang in installed_languages if lang.code == "en")
        self.to_lang = next(lang for lang in installed_languages if lang.code == "ar")

        self.translation = self.from_lang.get_translation(self.to_lang)

        # -------- Room Knowledge (English for detection logic) --------
        self.ROOMS = {
            "Living room": ["couch", "sofa", "tv", "remote", "chair"],
            "Bedroom": ["bed", "lamp"],
            "Kitchen": ["refrigerator", "sink", "cup"],
            "Bathroom": ["toilet", "sink"],
            "Office": ["laptop", "keyboard", "mouse", "monitor"],
            "Outside": ["car", "bus", "truck", "tree", "person"]
        }

        self.camera_cmd = [
            "rpicam-still",
            "--nopreview",
            "--width", str(self.WIDTH),
            "--height", str(self.HEIGHT),
            "-o", "snapshot.jpg"
        ]

    # -------- Piper Arabic Voice --------
    def speak(self, text):

        command = (
            f'echo "{text}" | '
            f'/home/team_extreme/piper/piper '
            f'--model /home/team_extreme/piper/ar_JO-kareem-medium.onnx '
            f'--length-scale 1.0 '
            f'--output-raw --sample-rate 22050 | '
            f'pw-play --raw --rate 22050 --channels 1 --format s16 -'
        )

        process = subprocess.Popen(
            command,
            shell=True
        )

        process.wait()

    # -------- Detect Location --------
    def detect_location(self, detected_objects):

        scores = {}

        for room, objects in self.ROOMS.items():
            score = sum(1 for obj in detected_objects if obj in objects)
            scores[room] = score

        best_room = max(scores, key=scores.get)

        if scores[best_room] == 0:
            return "Unknown place"

        return best_room

    # -------- MAIN --------
    def run(self):

        print("Starting camera preview...")

        cap_cmd = [
            "rpicam-vid",
            "--nopreview",
            "--width", "1920",
            "--height", "1080",
            "--framerate", "30",
            "--codec", "yuv420",
            "-t", "3000",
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

        while time.time() - start_time < 3:

            raw = proc.stdout.read(size)

            if len(raw) != size:
                break

            yuv = np.frombuffer(
                raw,
                dtype=np.uint8
            ).reshape((HEIGHT * 3 // 2, WIDTH))

            frame = cv2.cvtColor(
                yuv,
                cv2.COLOR_YUV2BGR_I420
            )

            frame = cv2.rotate(
                frame,
                cv2.ROTATE_90_CLOCKWISE
            )


            screen_w = 1920
            screen_h = 1080

            h, w = frame.shape[:2]

            scale = min(screen_w / w, screen_h / h)

            new_w = int(w * scale)
            new_h = int(h * scale)

            resized = cv2.resize(
                frame,
                (new_w, new_h),
                interpolation=cv2.INTER_LANCZOS4
            )

            canvas = np.zeros(
                (screen_h, screen_w, 3),
                dtype=np.uint8
            )

            x = (screen_w - new_w) // 2
            y = (screen_h - new_h) // 2

            canvas[y:y+new_h, x:x+new_w] = resized

            cv2.imshow(
                "Environment Preview",
                canvas
            )

            cv2.waitKey(1)

        proc.terminate()

        cv2.destroyAllWindows()

        print("Taking photo...")

        subprocess.run(self.camera_cmd)

        img = cv2.imread("snapshot.jpg")
        img = cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE)
        cv2.imwrite("snapshot_rotated.jpg",img)
        

        if img is None:
            self.speak("حدث خطأ في الكاميرا")
            return

        print("Running detection...")
        results = self.model(img, imgsz=960, conf=0.25, verbose=False)

        detected_objects = []

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                name = self.model.names[cls]
                detected_objects.append(name)

        if not detected_objects:
            self.speak("لا أستطيع التعرف على أي عناصر")
            return

        # -------- Count Objects --------
        object_counts = {}
        for obj in detected_objects:
            object_counts[obj] = object_counts.get(obj, 0) + 1

        # -------- Build English Sentence --------
        description_parts = []

        for obj, count in object_counts.items():
            if count == 1:
                description_parts.append(f"a {obj}")    
            else:
                description_parts.append(f"{count} {obj}s")

        if len(description_parts) == 1:
            objects_sentence = description_parts[0]
        else:
            objects_sentence = ", ".join(description_parts[:-1])
            objects_sentence += " and " + description_parts[-1]

        location = self.detect_location(detected_objects)

        english_sentence = f"I see {objects_sentence}. You are in the {location}."

        print("English:", english_sentence)

        # -------- Translate to Arabic --------
        try:
            arabic_sentence = self.translation.translate(english_sentence)
            print("Arabic:", arabic_sentence)
        except Exception as e:
            print("Translation Error:", e)
            arabic_sentence = english_sentence

        # -------- Speak Arabic --------
        self.speak(arabic_sentence)
        
        print("Program Finished")
        os._exit(0)


if __name__ == "__main__":
    app = SnapshotDetection()
    app.run()
