import cv2
import numpy as np


# 🔹 Blur detection (sharpness)
def blur_score(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


# 🔹 Lighting (brightness)
def lighting_score(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)


# 🔹 Contrast check (NEW 🔥)
def contrast_score(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return gray.std()


# 🔹 Face size check (NEW 🔥)
def is_large_enough(face, min_size=80):
    h, w = face.shape[:2]
    return h >= min_size and w >= min_size


# 🔥 MAIN QUALITY FUNCTION
def is_good(face, debug=False):
    b = blur_score(face)
    l = lighting_score(face)
    c = contrast_score(face)

    # 🔹 Tunable thresholds
    BLUR_MIN = 60
    LIGHT_MIN = 60
    LIGHT_MAX = 180
    CONTRAST_MIN = 30

    conditions = {
        "blur": b > BLUR_MIN,
        "lighting": LIGHT_MIN < l < LIGHT_MAX,
        "contrast": c > CONTRAST_MIN,
        "size": is_large_enough(face)
    }

    if debug:
        print(f"Blur: {b:.2f}, Light: {l:.2f}, Contrast: {c:.2f}")
        print("Checks:", conditions)

    return all(conditions.values())