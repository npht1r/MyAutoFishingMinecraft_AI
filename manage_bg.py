import os
from pydub import AudioSegment

input_path = r"D:\Code\Project\Fishing_minecraft\Sound\Dataset\background\alltime.wav"

audio = AudioSegment.from_wav(input_path)

time = 2000

base_dir = os.path.dirname(input_path)

if base_dir == "":
    base_dir = "."

for i in range(0, len(audio), time):
    cut =   audio[i:i+time]
    output_path = os.path.join(base_dir,f"sound_{i//time}.wav")
    cut.export(output_path, format="wav")


