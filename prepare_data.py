import numpy as np
import os

words = ["FIRE","POLICE","IDLE","HELP"]
for word in words:
    if os.path.exists(f"{word}.npy"):
        data = np.load(f"{word}.npy", allow_pickle=True)
        print(f"Word: {word} | Samples: {len(data)} | Frames in first sample: {len(data[0])}")
    else:
        print(f"Missing file for {word}")