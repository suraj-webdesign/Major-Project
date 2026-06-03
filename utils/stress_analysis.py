def classify_stress(hrv):
    if hrv == 0:
        return "WAITING"
    elif hrv < 0.08:
        return "HIGH"
    elif hrv < 0.18:
        return "MODERATE"
    else:
        return "CALM"