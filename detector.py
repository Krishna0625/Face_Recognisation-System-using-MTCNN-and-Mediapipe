import mediapipe as mp
import cv2

mp_face_mesh = mp.solutions.face_mesh

# 🔥 Optimized FaceMesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# 🔹 Get landmarks
def get_face_landmarks(frame):
    if frame is None:
        return None

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return None

    return results.multi_face_landmarks[0]


# 🔥 NEW: Get bounding box (VERY USEFUL)
def get_face_bbox(frame, landmarks):
    h, w, _ = frame.shape

    xs = [int(lm.x * w) for lm in landmarks.landmark]
    ys = [int(lm.y * h) for lm in landmarks.landmark]

    x1, x2 = max(min(xs), 0), min(max(xs), w)
    y1, y2 = max(min(ys), 0), min(max(ys), h)

    return x1, y1, x2, y2