import os
import shutil

file = r"D:\Code\Project\Fishing_minecraft\Sound\New_DataSet\fish\s5.wav"
path = r"D:\Code\Project\Fishing_minecraft\Sound\New_DataSet\fish"


for i in range(401,501):
    add_file = os.path.join(path,f"sound_{i}.wav")
    shutil.copy(file,add_file)


