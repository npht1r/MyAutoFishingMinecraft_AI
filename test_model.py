import time
import numpy as np
import sounddevice as sd
import pyautogui
import joblib
from collections import deque
from train import extract_features_from_array
from train import extract_features

clf = joblib.load("fish_detector.pkl")
for i in range(1,7):
    feat = extract_features(f"sound_{i}.wav")
    result = clf.predict([feat])  # ต้องห่อด้วย [] เพราะโมเดลรับ input เป็น "list ของ samples" เสมอ แม้จะทำนายทีละไฟล์
    proba = clf.predict_proba([feat])[0]
    print(f"Sound {i} : background={proba[0]:.3f}, fish={proba[1]:.3f}")
    if result[0] == 1:
        print("Is Fishing Sound");
    else:
        print("No Fishing Sound");
    
