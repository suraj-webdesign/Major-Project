import cv2
import time
import csv
import numpy as np
import pandas as pd
import joblib

from face_module.face_mesh_detector import FaceMeshDetector
from utils.signal_processing import get_bpm_and_hrv
from utils.stress_analysis import classify_stress

# Load ML model
model = joblib.load("stress_model.pkl")

# Initialize
cap = cv2.VideoCapture(0)
detector = FaceMeshDetector()

signal_buffer = []
buffer_size = 150  # ~5 sec buffer (30 FPS)

recording = False
log_file = None
writer = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame, roi = detector.get_forehead_roi(frame)

    if roi is not None:
        green_mean = np.mean(roi[:, :, 1])  # green channel
        signal_buffer.append(green_mean)

        if len(signal_buffer) > buffer_size:
            signal_buffer.pop(0)

        # Calculate only when buffer full
        if len(signal_buffer) == buffer_size:
            fps = 30
            bpm, hrv = get_bpm_and_hrv(signal_buffer, fps)

            # ML prediction (FIXED WARNING)
            input_data = pd.DataFrame([[bpm, hrv]], columns=["bpm", "hrv"])
            stress = model.predict(input_data)[0]

            # Fallback (safety)
            if stress not in ["CALM", "MODERATE", "HIGH"]:
                stress = classify_stress(hrv)

            # Display
            cv2.putText(frame, f"BPM: {int(bpm)}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(frame, f"HRV: {round(hrv, 3)}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            cv2.putText(frame, f"Stress: {stress}", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Save to CSV if recording
            if recording and writer:
                writer.writerow([time.time(), bpm, hrv, stress])

    # Recording status display
    status = "ON" if recording else "OFF"
    cv2.putText(frame, f"Recording: {status}", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Stress Detection (AI)", frame)

    key = cv2.waitKey(1) & 0xFF

    # ▶ Start Recording
    if key == ord('r') and not recording:
        filename = f"data/{time.strftime('%Y%m%d_%H%M%S')}.csv"
        log_file = open(filename, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(["timestamp", "bpm", "hrv", "stress"])
        recording = True
        print(f"Recording started: {filename}")

    # ⏹ Stop Recording
    elif key == ord('e') and recording:
        recording = False
        log_file.close()
        print("Recording stopped.")

    # ❌ Quit
    elif key == ord('q'):
        break

# Cleanup
if log_file is not None:
    log_file.close()

cap.release()
cv2.destroyAllWindows()