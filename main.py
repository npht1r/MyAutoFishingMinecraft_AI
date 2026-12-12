import time
import numpy as np
import sounddevice as sd
import pyautogui
import joblib
from collections import deque

from train import extract_features_from_array

SAMPLE_RATE = 44100
CLIP_DURATION = 2
POLL_INTERVAL = 0.3
COOLDOWN = 2

clf = joblib.load("fish_detector.pkl")
buffer_len = int(SAMPLE_RATE * CLIP_DURATION)
ring_buffer = deque(maxlen=buffer_len)

def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)
    mono = indata[:, 0] if indata.ndim > 1 else indata
    ring_buffer.extend(mono.copy())

def main():
    print("Start Recording...")
    proba_bag = []
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=2,
        device=23,
        callback=audio_callback,
    ):
        while True:
            if len(ring_buffer) < buffer_len:
                time.sleep(POLL_INTERVAL)
                continue
            clip = np.array(ring_buffer)
            feat = extract_features_from_array(clip, SAMPLE_RATE)
            result = clf.predict([feat])
            proba = clf.predict_proba([feat])[0]
            print(f"result : {result}")
            print(f"probality bite : {proba[1]} probality backgroud : {proba[0]}")
            if result[0] == 1:
                print("status : Bite!!!!!!!\n",f"Probality bite : {proba[1]} Probality backgroud : {proba[0]}")
                pyautogui.click(button="right")
                time.sleep(COOLDOWN)
                pyautogui.click(button="right")
                ring_buffer.clear()
            else:
                time.sleep(POLL_INTERVAL)
            

if __name__ == "__main__":
    main()


