import cv2
import numpy as np


# 🔹 Preprocessing (IMPROVED)
def preprocess(face):
    face = cv2.resize(face, (160, 160))
    face = face / 255.0   # 🔥 normalization
    return face


# 🔥 IMPROVED POSE DETECTION (relative to eyes)
def get_pose(landmarks, w):
    nose = landmarks.landmark[1]
    left_eye = landmarks.landmark[33]
    right_eye = landmarks.landmark[263]

    # Convert to pixel
    nose_x = nose.x * w
    left_x = left_eye.x * w
    right_x = right_eye.x * w

    face_center = (left_x + right_x) / 2
    face_width = abs(right_x - left_x)

    offset = (nose_x - face_center) / face_width

    if offset < -0.20:
        return "LEFT"
    elif offset > 0.20:
        return "RIGHT"
    return "CENTER"


# 🔥 FIXED FACE ALIGNMENT (rotate around eyes center)
def align_face(frame, landmarks):
    h, w, _ = frame.shape

    left_eye = landmarks.landmark[33]
    right_eye = landmarks.landmark[263]

    x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
    x2, y2 = int(right_eye.x * w), int(right_eye.y * h)

    # angle between eyes
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

    # 🔥 rotate around midpoint of eyes
    center = ((x1 + x2) // 2, (y1 + y2) // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1)
    aligned = cv2.warpAffine(frame, M, (w, h))

    return aligned


# 🔥 SAFER DYNAMIC CROPPING
def dynamic_crop(frame, landmarks):
    h, w, _ = frame.shape

    xs = [int(lm.x * w) for lm in landmarks.landmark]
    ys = [int(lm.y * h) for lm in landmarks.landmark]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    face_width = x_max - x_min
    face_height = y_max - y_min

    # 🔥 controlled margins
    margin_x = int(face_width * 0.5)
    margin_y = int(face_height * 0.6)

    x1 = max(x_min - margin_x, 0)
    x2 = min(x_max + margin_x, w)
    y1 = max(y_min - margin_y, 0)
    y2 = min(y_max + margin_y, h)

    face = frame[y1:y2, x1:x2]

    # 🔴 safety check
    if face.size == 0:
        return None

    return face