import cv2
import pandas as pd
import numpy as np
import mediapipe.python.solutions.face_mesh as mp_face_mesh
from utils import LIP_INDICES
import time

def record_word(word_label, num_samples=20):
    face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
    cap = cv2.VideoCapture(0)
    all_data = []

    print(f"Ready to record '{word_label}'. You will record {num_samples} samples.")
    
    for i in range(num_samples):
        print(f"Sample {i+1}/{num_samples}: Press 'r' to start recording 2 seconds...")
        while True:
            ret, frame = cap.read()
            cv2.putText(frame, f"Word: {word_label} | Sample: {i+1}", (10,30), 1, 1, (255,255,255), 1)
            cv2.imshow('Recorder', frame)
            if cv2.waitKey(1) & 0xFF == ord('r'): break
        
        # Record for 2 seconds (roughly 30-60 frames)
        start_time = time.time()
        sample_frames = []
        
        while time.time() - start_time < 2:
            ret, frame = cap.read()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = face_mesh.process(rgb)
            
            if res.multi_face_landmarks:
                landmarks = res.multi_face_landmarks[0]
                # Get the center of the mouth (average of all lip points)
                pts = np.array([[landmarks.landmark[idx].x, landmarks.landmark[idx].y] for idx in LIP_INDICES])
                center = pts.mean(axis=0)
                width = np.linalg.norm(pts[0] - pts[10])
                relative_pts = (pts - center) / (width + 1e-6)
                relative_pts = relative_pts.flatten()
                sample_frames.append(relative_pts)
            
            cv2.imshow('Recorder', frame)
            cv2.waitKey(1)

        all_data.append(sample_frames)
        print("Captured!")

    # Save to a file
    np.save(f"{word_label}.npy", np.array(all_data, dtype=object))
    print(f"Saved {word_label}.npy")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Start with one word to test
    record_word("IDLE", num_samples=20)