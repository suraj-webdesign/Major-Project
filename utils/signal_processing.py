import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

# Bandpass filter (heart rate range)
def bandpass_filter(signal, fs, low=0.7, high=4.0):
    nyquist = 0.5 * fs
    low = low / nyquist
    high = high / nyquist
    b, a = butter(2, [low, high], btype='band')
    return filtfilt(b, a, signal)


def get_bpm_and_hrv(signal_buffer, fps):
    if len(signal_buffer) < 100:
        return 0, 0

    signal = np.array(signal_buffer)

    # normalize
    signal = (signal - np.mean(signal)) / np.std(signal)

    # filter
    filtered = bandpass_filter(signal, fps)

    # find peaks
    peaks, _ = find_peaks(filtered, distance=fps/2)

    if len(peaks) < 2:
        return 0, 0

    # RR intervals
    rr_intervals = np.diff(peaks) / fps

    # BPM
    bpm = 60 / np.mean(rr_intervals)

    # HRV (std of RR intervals)
    hrv = np.std(rr_intervals)

    return bpm, hrv