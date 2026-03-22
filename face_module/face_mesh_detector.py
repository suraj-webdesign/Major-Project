import cv2
import mediapipe as mp
import numpy as np


mp_face = mp.solutions.face_mesh


class FaceMeshDetector:
    def __init__(self):
        self.face_mesh = mp_face.FaceMesh()

    def extract_forehead_signal(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                h, w, _ = frame.shape

                x = int(face_landmarks.landmark[10].x * w)
                y = int(face_landmarks.landmark[10].y * h)

                roi = frame[y-20:y+20, x-20:x+20]

                if roi.size > 0:
                    green_mean = np.mean(roi[:, :, 1])
                    cv2.rectangle(frame, (x-20, y-20),
                                  (x+20, y+20), (0,255,0), 2)
                    return green_mean

        return None