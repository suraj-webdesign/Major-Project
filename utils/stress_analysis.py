def classify_stress(hrv):
    if hrv == 0:
        return "WAITING"
    elif hrv < 0.05:
        return "HIGH"
    elif hrv < 0.12:
        return "MODERATE"
    else:
        return "CALM"