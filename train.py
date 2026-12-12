import os
import numpy as np
import pyautogui
import librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import sounddevice as sd
from collections import deque


#    Setting
SAMPLE_RATE = 44100
CLIP_DURATION = 2       
N_MELS = 64                  # ความละเอียดแกนความถี่ของ mel-spectrogram
FIXED_FRAMES = 173            # ความยาวคงที่ของแกนเวลา (ปรับตาม duration/hop_length)

FISH_DIR = r"D:\Code\Project\Fishing_minecraft\Sound\New_DataSet\Fish"
BG_DIR = r"D:\Code\Project\Fishing_minecraft\Sound\New_DataSet\Background"


def extract_features_from_array(y, sr):
    target_len = int(SAMPLE_RATE * CLIP_DURATION)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
        
    y = y / (np.max(np.abs(y)) + 1e-6)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    if mel_db.shape[1] < FIXED_FRAMES:
        mel_db = np.pad(mel_db, ((0, 0), (0, FIXED_FRAMES - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :FIXED_FRAMES]
    return mel_db.flatten()

def extract_features(filepath):
    y, sr = librosa.load(filepath, sr=SAMPLE_RATE)
    return extract_features_from_array(y, sr)

def load_dataset():
    x, y = [], []
    for file in os.listdir(FISH_DIR):
        if file.endswith(".wav"):
            x.append(extract_features(os.path.join(FISH_DIR, file)))
            y.append(1)   # fish 
    for file in os.listdir(BG_DIR):
        if file.endswith(".wav"):
            x.append(extract_features(os.path.join(BG_DIR, file)))
            y.append(0)    #background
    return np.array(x), np.array(y)

def main():
    x , y =load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(
        n_estimators=200,   # จำนวนต้นไม้ใน forest
        max_depth=10,       # จำกัดความลึก กัน overfit
        random_state=42,
        class_weight="balanced" 
    )
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)
    print(classification_report(y_test, y_pred, target_names=["background", "fish"]))
    joblib.dump(clf, "fish_detector.pkl")


if __name__ == "__main__":
    main()