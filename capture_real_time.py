import time
import numpy as np
import os
import sounddevice as sd
from collections import deque
import soundfile as sf


SAMPLE_RATE = 44100
CLIP_DURATION = 2
POLL_INTERVAL = 0.3
COOLDOWN = 1.0
path = r"D:\Code\Project\Fishing_minecraft\save_capture_running"

buffer_len = int(SAMPLE_RATE * CLIP_DURATION)
ring_buffer = deque(maxlen=buffer_len)

def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)
    mono = indata[:, 0] if indata.ndim > 1 else indata
    ring_buffer.extend(mono.copy())

def clear_files():
    for file in os.listdir(path):
        filepath = os.path.join(path,file)

        if os.path.isfile(filepath):
            os.remove(filepath)

def main():
    print("Start Recording...")
    cnt = 1
    clear_files()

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
            filename = f"{path}\sound_{cnt}.wav"
            sf.write(filename, clip, SAMPLE_RATE)
            print("Back Up {cnt} files")
            cnt+=1
            ring_buffer.clear()

if __name__ == "__main__":
    main()

