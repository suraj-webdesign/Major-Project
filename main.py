import cv2
import os
import csv
import time
from datetime import datetime

from face_module.face_mesh_detector import FaceMeshDetector
from utils.signal_processing import calculate_bpm_hrv
from utils.stress_analysis import classify_stress


DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

detector = FaceMeshDetector()

cap = cv2.VideoCapture(0)

fps = 30
signal_buffer = []
bpm_history = []

recording = False
log_file = None
writer = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    green_signal = detector.extract_forehead_signal(frame)

    if green_signal is not None:
        signal_buffer.append(green_signal)

    bpm, hrv = calculate_bpm_hrv(signal_buffer, fps, bpm_history)
    stress = classify_stress(hrv)

    if recording and writer is not None:
        writer.writerow([time.time(), bpm, hrv, stress])

    cv2.putText(frame, f"BPM: {int(bpm)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"HRV: {hrv:.3f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.putText(frame, f"Stress: {stress}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    status = "Recording: ON" if recording else "Recording: OFF"
    cv2.putText(frame, status, (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.imshow("Stress Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') and not recording:
        filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
        filepath = os.path.join(DATA_DIR, filename)
        log_file = open(filepath, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(["timestamp", "bpm", "hrv", "stress"])
        recording = True
        print(f"Recording started: {filename}")

    elif key == ord('e') and recording:
        recording = False
        log_file.close()
        print("Recording stopped.")

    elif key == ord('q'):
        break

if log_file is not None:
    log_file.close()

cap.release()
cv2.destroyAllWindows()