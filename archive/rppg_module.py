import cv2
import mediapipe as mp
import numpy as np
import os
import csv
import time
from datetime import datetime
from scipy.signal import butter, filtfilt, find_peaks

# ==============================
# Create data folder if not exists
# ==============================
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# ==============================
# Bandpass Filter
# ==============================
def bandpass_filter(signal, fs, low=0.7, high=3.0, order=3):
    nyq = 0.5 * fs
    low /= nyq
    high /= nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)

# ==============================
# Setup
# ==============================
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh()

cap = cv2.VideoCapture(0)

fps = 30
signal_buffer = []
bpm_history = []

recording = False
log_file = None
writer = None

# ==============================
# Main Loop
# ==============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    bpm = 0
    hrv = 0
    stress = "WAITING"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape

            x = int(face_landmarks.landmark[10].x * w)
            y = int(face_landmarks.landmark[10].y * h)

            roi = frame[y-20:y+20, x-20:x+20]

            if roi.size > 0:
                green_mean = np.mean(roi[:, :, 1])
                signal_buffer.append(green_mean)

                cv2.rectangle(frame, (x-20, y-20), (x+20, y+20), (0,255,0), 2)

    # ==============================
    # BPM + HRV Calculation
    # ==============================
    if len(signal_buffer) > 300:
        sig = np.array(signal_buffer[-300:])
        sig = (sig - np.mean(sig)) / np.std(sig)

        filtered = bandpass_filter(sig, fps)

        peaks, _ = find_peaks(filtered, distance=fps/2)

        if len(peaks) > 2:
            rr = np.diff(peaks) / fps
            bpm = 60 / np.mean(rr)

            bpm_history.append(bpm)
            if len(bpm_history) > 10:
                bpm_history.pop(0)

            bpm = np.mean(bpm_history)
            hrv = np.std(rr)

            if hrv < 0.05:
                stress = "HIGH"
            elif hrv < 0.12:
                stress = "MEDIUM"
            else:
                stress = "NORMAL"

    # ==============================
    # Logging if recording
    # ==============================
    if recording and writer is not None:
        writer.writerow([time.time(), bpm, hrv, stress])

    # ==============================
    # Overlay Text
    # ==============================
    cv2.putText(frame, f"BPM: {int(bpm)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"HRV: {hrv:.3f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.putText(frame, f"Stress: {stress}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    status_text = "Recording: ON" if recording else "Recording: OFF"
    cv2.putText(frame, status_text, (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.imshow("Stress Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    # Start recording
    if key == ord('s') and not recording:
        filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
        filepath = os.path.join(DATA_DIR, filename)
        log_file = open(filepath, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(["timestamp", "bpm", "hrv", "stress"])
        recording = True
        print(f"Recording started: {filename}")

    # Stop recording
    elif key == ord('e') and recording:
        recording = False
        log_file.close()
        print("Recording stopped.")

    # Quit
    elif key == ord('q'):
        break

# ==============================
# Cleanup
# ==============================
if log_file is not None:
    log_file.close()

cap.release()
cv2.destroyAllWindows()