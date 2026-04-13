import cv2
import mediapipe as mp
# This is the "Hard Import" to bypass the AttributeError
import mediapipe.python.solutions.face_mesh as mp_face_mesh 
import mediapipe.python.solutions.drawing_utils as mp_drawing

def verify_stack():
    # Use the specific object we imported above
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        # Draw status
        status = "READY: Face Found" if results.multi_face_landmarks else "WAITING: No Face"
        color = (0, 255, 0) if results.multi_face_landmarks else (0, 0, 255)
        cv2.putText(frame, status, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        cv2.imshow('Phase 1 - Final Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    verify_stack()