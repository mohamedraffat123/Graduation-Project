# ======================================================
# BASIR VOICE ASSISTANT
# ======================================================

import sounddevice as sd
import queue
import json
import numpy as np
import time
import subprocess
import re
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



from vosk import Model, KaldiRecognizer, SetLogLevel

import argostranslate.translate

# =========================
# HIDE VOSK LOGS
# =========================
SetLogLevel(-1)

# =========================
# CONFIG
# =========================
MODEL_PATH = "/home/team_extreme/models/vosk-model-ar-mgb2-0.4"

PIPER_PATH = "/home/team_extreme/piper/piper"

PIPER_MODEL = "/home/team_extreme/piper/ar_JO-kareem-medium.onnx"

ASSISTANT_NAME = "بصير"

WAKE_WORD = "يا " + ASSISTANT_NAME

MIC_SAMPLE_RATE = 48000

VOSK_SAMPLE_RATE = 16000

devices = sd.query_devices()

INPUT_DEVICE_ID = None

for i, dev in enumerate(devices):

    name = dev["name"].lower()

    print(i, dev["name"])

    if "usb audio" in name:
        INPUT_DEVICE_ID = i
        break

if INPUT_DEVICE_ID is None:
    INPUT_DEVICE_ID = sd.default.device[0]

print("Mic Device =", INPUT_DEVICE_ID)

RESAMPLE_FACTOR = int(
    MIC_SAMPLE_RATE / VOSK_SAMPLE_RATE
)

AUDIO_QUEUE = queue.Queue()

assistant_busy = False

# =========================
# SPEAK
# =========================
def speak(text):

    print("🔊 Basir:", text)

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

        process1.stdin.write(
            text.encode("utf-8")
        )

        process1.stdin.close()

        process2.wait()

        process1.wait()

    except Exception as e:

        print(f"❌ TTS Error: {e}")

# =========================
# NORMALIZE ARABIC
# =========================
def normalize_arabic(text):

    text = re.sub("[إأآا]", "ا", text)

    text = re.sub("ى", "ي", text)

    text = re.sub("ؤ", "و", text)

    text = re.sub("ئ", "ي", text)

    text = re.sub("ة", "ه", text)

    text = re.sub(
        "[ًٌٍَُِّْـ]",
        "",
        text
    )

    return text.strip()

# =========================
# FIX WAKE WORD
# =========================
def correct_wake_word(text):

    variants = [
        "بسيط",
        "مصير",
        "بصير",
        "بصيير",
        "بصيرر",
        "مسير",
        "بسير"
    ]

    for v in variants:

        if v in text:

            text = text.replace(
                v,
                "بصير"
            )

    return text

# =========================
# EXTRACT TARGET
# =========================
def extract_search_target(command):

    command = normalize_arabic(command)

    keywords = [
        "دور على",
        "ابحث عن",
        "ابحث",
        "دور",
        "اريد",
        "اين"
    ]

    for key in keywords:

        if key in command:

            target = command.split(
                key,
                1
            )[1].strip()

            target = target.replace(
                "على",
                ""
            )

            target = target.replace(
                "لي",
                ""
            )

            target = target.strip()

            if target:

                return target

    return None

# =========================
# TRANSLATE AR -> EN
# =========================
def translate_to_english(text):

    CUSTOM_OBJECTS = {

        "شخص": "person",
        "انسان": "person",
        "رجل": "person",

        "كرسي": "chair",

        "كتاب": "book",

        "هاتف": "cell phone",
        "موبايل": "cell phone",

        "زجاجه": "bottle",

        "قط": "cat",

        "كلب": "dog",

        "سياره": "car"
    }

    text = normalize_arabic(text)

    # =====================
    # CUSTOM MAP
    # =====================
    if text in CUSTOM_OBJECTS:

        return CUSTOM_OBJECTS[text]

    # =====================
    # ARGOS TRANSLATE
    # =====================
    try:

        installed_languages = (
            argostranslate.translate
            .get_installed_languages()
        )

        from_lang = next(
            lang for lang in installed_languages
            if lang.code == "ar"
        )

        to_lang = next(
            lang for lang in installed_languages
            if lang.code == "en"
        )

        translation = (
            from_lang.get_translation(
                to_lang
            )
        )

        translated_text = (
            translation.translate(text)
        )

        translated_text = (
            translated_text
            .lower()
            .replace(".", "")
            .strip()
        )

        return translated_text

    except Exception as e:

        print(
            "❌ Translation Error:",
            e
        )

        return text

# =========================
# COMMAND ROUTER
# =========================
def command_router(command):

    global assistant_busy

    if assistant_busy:
        speak("انتظر حتى أنتهي من المهمة الحالية")
        return

    assistant_busy = True

    command = normalize_arabic(command)

    print("🧠 Processing:", command)

    # =====================
    # ENVIRONMENT
    # =====================
    if any(x in command for x in [
        "حول",
        "ماذا حولي",
        "ماذا امامي"
    ]):

        try:

            speak("جاري فحص البيئة")

            process = subprocess.Popen([
                "python3",
                "/home/team_extreme/models/Environment.py"
            ])

            process.wait()

        finally:

            while not AUDIO_QUEUE.empty():
                try:
                    AUDIO_QUEUE.get_nowait()
                except:
                    pass

            assistant_busy = False

        return


    # =====================
    # OCR
    # =====================
    elif any(x in command for x in [
        "اقرا",
        "اقرأ"
    ]):

        try:

            speak("جاري قراءة النص")

            process = subprocess.Popen([
                "python3",
                "/home/team_extreme/models/camera_ocr.py"
            ])

            process.wait()

        finally:

            while not AUDIO_QUEUE.empty():
                try:
                    AUDIO_QUEUE.get_nowait()
                except:
                    pass

            assistant_busy = False

        return


    # =====================
    # OBJECT SEARCH
    # =====================
    elif any(x in command for x in [
        "اين",
        "اريد",
        "ابحث",
        "دور"
    ]):

        try:

            target_ar = extract_search_target(command)

            if not target_ar:

                speak("ماذا تريد ان ابحث عنه")
                return

            target_en = translate_to_english(target_ar)

            target_en = (
                target_en
                .replace(".", "")
                .strip()
                .lower()
            )

            print(f"🎯 Arabic : {target_ar}")
            print(f"🎯 English: {target_en}")

            speak(f"جاري البحث عن {target_ar}")

            process = subprocess.run(
                [
                    "python3",
                    "/home/team_extreme/models/detector.py",
                    target_en
                ],
                capture_output=True,
                text=True
            )

            output = process.stdout.strip()

            print(output)

            if "RESULT:FOUND:" in output:

                result = output.split(
                    "RESULT:FOUND:"
                )[1].strip()

                parts = result.split(":")

                direction = parts[1]

                speak(
                    f"تم العثور على "
                    f"{target_ar} "
                    f"{direction}"
                )

            elif "RESULT:NOT_FOUND:" in output:

                speak(
                    f"لم استطع العثور على "
                    f"{target_ar}"
                )

            else:

                speak(
                    "حدث خطأ اثناء البحث"
                )

        finally:

            while not AUDIO_QUEUE.empty():
                try:
                    AUDIO_QUEUE.get_nowait()
                except:
                    pass

            assistant_busy = False

        return


    # =====================
    # UNKNOWN
    # =====================
    else:

        print("❓ Unknown Intent")

        assistant_busy = False
    
# =========================
# AUDIO CALLBACK
# =========================
def audio_callback(
    indata,
    frames,
    time_info,
    status
):

    if status:

        print(
            f"⚠️ Audio Status: {status}"
        )

    AUDIO_QUEUE.put(bytes(indata))

# =========================
# START ASSISTANT
# =========================
def start_assistant():

    print(
        f"🔵 Initializing Basir "
        f"({MIC_SAMPLE_RATE}Hz "
        f"-> "
        f"{VOSK_SAMPLE_RATE}Hz)"
    )

    try:

        model = Model(MODEL_PATH)

        recognizer = KaldiRecognizer(
            model,
            VOSK_SAMPLE_RATE
        )

        print("✅ Basir Ready")

    except Exception as e:

        print(
            f"❌ Model Error: {e}"
        )

        return

    speak("انا جاهز")

    last_speech_time = time.time()

    sentence_buffer = ""

    print(
        f"🎙 Listening on device "
        f"{INPUT_DEVICE_ID}..."
    )

    try:
        print(sd.query_devices())
        with sd.RawInputStream(
            samplerate=MIC_SAMPLE_RATE,
            blocksize=MIC_SAMPLE_RATE // 5,
            dtype="int16",
            channels=1,
            device=INPUT_DEVICE_ID,
            callback=audio_callback
        ):

            while True:

                if assistant_busy:

                    while not AUDIO_QUEUE.empty():
                        try:
                            AUDIO_QUEUE.get_nowait()
                        except:
                            pass

                    sentence_buffer = ""

                    time.sleep(0.05)
                    continue

                data = AUDIO_QUEUE.get()

                audio_np = np.frombuffer(
                    data,
                    dtype=np.int16
                )

                # =====================
                # DOWNSAMPLE
                # =====================
                resampled_data = (
                    audio_np[
                        ::RESAMPLE_FACTOR
                    ]
                )

                # =====================
                # ENERGY
                # =====================
                energy = np.abs(
                    resampled_data
                ).mean()

                if energy > 300:

                    last_speech_time = (
                        time.time()
                    )

                # =====================
                # SPEECH RECOGNITION
                # =====================
                if recognizer.AcceptWaveform(
                    resampled_data.tobytes()
                ):

                    result = json.loads(
                        recognizer.Result()
                    )

                    text = result.get(
                        "text",
                        ""
                    ).strip()

                    if text:

                        sentence_buffer += (
                            " " + text
                        )

                # =====================
                # END OF SPEECH
                # =====================
                if (
                    time.time()
                    - last_speech_time
                    > 0.5
                ):

                    final_text = (
                        sentence_buffer
                        .strip()
                    )

                    if final_text:

                        final_text = (
                            correct_wake_word(
                                final_text
                            )
                        )

                        print(
                            "📝 Heard:",
                            final_text
                        )

                        # =====================
                        # WAKE WORD
                        # =====================
                        if WAKE_WORD in final_text:

                            command = (
                                final_text
                                .split(WAKE_WORD)[-1]
                                .strip()
                            )

                            if command:

                                command_router(
                                    command
                                )

                            else:

                                speak("نعم")

                        # =====================
                        # STOP
                        # =====================
                        if "توقف" in final_text:

                            speak(
                                "مع السلامة"
                            )

                            return

                    sentence_buffer = ""

    except Exception as e:

        print(
            f"❌ Runtime Error: {e}"
        )

# =========================
# MAIN
# =========================
if __name__ == "__main__":

    start_assistant()
