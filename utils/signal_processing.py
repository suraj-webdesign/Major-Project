import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


def bandpass_filter(signal, fs, low=0.7, high=3.0, order=3):
    nyq = 0.5 * fs
    low /= nyq
    high /= nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)


def calculate_bpm_hrv(signal_buffer, fps, bpm_history):
    bpm = 0
    hrv = 0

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

    return bpm, hrv