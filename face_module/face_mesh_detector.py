import cv2
import mediapipe as mp

class FaceMeshDetector:
    def __init__(self):
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh()
        self.mp_draw = mp.solutions.drawing_utils

    def get_forehead_roi(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        roi = None

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                h, w, _ = frame.shape

                # forehead landmark (index 10)
                x = int(face_landmarks.landmark[10].x * w)
                y = int(face_landmarks.landmark[10].y * h)

                # ROI box
                x1, y1 = x - 20, y - 20
                x2, y2 = x + 20, y + 20

                # boundary check
                if x1 > 0 and y1 > 0 and x2 < w and y2 < h:
                    roi = frame[y1:y2, x1:x2]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        return frame, roi