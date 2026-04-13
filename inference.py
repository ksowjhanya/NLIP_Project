import cv2
import torch
import numpy as np
import mediapipe.python.solutions.face_mesh as mp_face_mesh
from utils import LIP_INDICES
from model import LipNet
import collections

# 1. Setup Model (Matching the training update)
WORDS = ["FIRE", "POLICE", "IDLE", "HELP"]
model = LipNet(input_dim=80, num_classes=len(WORDS))
model.load_state_dict(torch.load("lip_model.pth"))
model.eval()

def run_inference():
    face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
    cap = cv2.VideoCapture(0)
    frame_buffer = collections.deque(maxlen=60)
    prediction = "Waiting..."

    while cap.isOpened():
        ret, frame = cap.read()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)
        
        if res.multi_face_landmarks:
            landmarks = res.multi_face_landmarks[0]
            pts = np.array([[landmarks.landmark[idx].x, landmarks.landmark[idx].y] for idx in LIP_INDICES])
            
            # --- FEATURE SCALING LOGIC ---
            center = pts.mean(axis=0)
            width = np.linalg.norm(pts[0] - pts[10]) # Mouth corners
            scaled_pts = (pts - center) / (width + 1e-6)
           # Inside your processing loop (Train & Inference)
# Instead of: final_x.append(scaled_pts.flatten())
# Use:
            diff = scaled_pts - previous_frame_pts # Movement since last frame
            final_x.append(np.hstack([scaled_pts.flatten(), diff.flatten()]))
            
            # Visual feedback (dots)
            for pt in pts:
                px = int(pt[0] * frame.shape[1])
                py = int(pt[1] * frame.shape[0])
                cv2.circle(frame, (px, py), 1, (0, 255, 0), -1)

        if len(frame_buffer) == 60:
            input_tensor = torch.FloatTensor(np.array([list(frame_buffer)]))
            with torch.no_grad():
                output = model(input_tensor)
                prob = torch.nn.functional.softmax(output, dim=1)
                conf, pred_idx = torch.max(prob, 1)
                
                word = WORDS[pred_idx.item()]
                # If it's 70% sure it's a word and NOT "IDLE", show it!
                if word != "IDLE" and conf.item() > 0.7:
                    prediction = f"{word} ({conf.item()*100:.0f}%)"
                elif word == "IDLE":
                    prediction = "Listening..."
                else:
                    prediction = "Analyzing..."

        # Overlay UI
        cv2.rectangle(frame, (0, 0), (450, 70), (0, 0, 0), -1)
        cv2.putText(frame, f"STATUS: {prediction}", (20, 45), 1, 1.8, (0, 255, 0), 2)
        
        cv2.imshow('ICU Assistant - Phase 6', frame)
        # Replace the buffer logic in your while loop:
if cv2.waitKey(1) & 0xFF == ord('s'):  # Press 's' to speak
    print("Recording...")
    temp_buffer = []
    for _ in range(60): # Force capture exactly 60 frames
        ret, frame = cap.read()
        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_face_landmarks:
            landmarks = res.multi_face_landmarks[0]
            pts = np.array([[landmarks.landmark[idx].x, landmarks.landmark[idx].y] for idx in LIP_INDICES])
            
            # SCALING (Crucial: Must match training exactly)
            center = pts.mean(axis=0)
            width = np.linalg.norm(pts[0] - pts[10])
            scaled_pts = (pts - center) / (width + 1e-6)
            temp_buffer.append(scaled_pts.flatten())
            
        cv2.imshow('Inference', frame)
        cv2.waitKey(1)
    
    # Predict only AFTER capturing the full word
    input_tensor = torch.FloatTensor(np.array([temp_buffer]))
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.nn.functional.softmax(output, dim=1)
        conf, pred_idx = torch.max(prob, 1)
        prediction = f"{WORDS[pred_idx.item()]} ({conf.item()*100:.0f}%)"

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_inference()