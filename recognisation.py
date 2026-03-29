import cv2
import numpy as np
import os
import time
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity

# 🔥 Load all users
data_path = "data"

embeddings = []
labels = []

for user in os.listdir(data_path):
    user_path = os.path.join(data_path, user)

    emb_path = os.path.join(user_path, "embeddings.npy")
    label_path = os.path.join(user_path, "labels.npy")

    if os.path.exists(emb_path):
        emb = np.load(emb_path)
        lab = np.load(label_path)

        embeddings.extend(emb)
        labels.extend(lab)

embeddings = np.array(embeddings)
labels = np.array(labels)

print("✅ Users loaded:", set(labels))

cap = cv2.VideoCapture(0)

THRESHOLD = 0.65
TOP_K = 3

# Preload Facenet model once to avoid repeated heavy init
print("⏳ Loading Facenet model...")
model = DeepFace.build_model("Facenet")
print("✅ Model loaded")

# Frame skipping to reduce per-frame inference
FRAME_SKIP = 2
frame_count = 0

last_text = "Initializing"
last_color = (0, 255, 255)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)

    try:
        # Only run embedding every N frames
        if frame_count % FRAME_SKIP == 0:
            face = cv2.resize(frame, (160, 160))

            result = DeepFace.represent(
                img_path=None,
                img=face,
                model_name="Facenet",
                model=model,
                enforce_detection=False
            )

            emb = None

            # Support multiple return formats
            if isinstance(result, list) and len(result) > 0:
                emb = np.array(result[0].get("embedding") or result[0].get("embeddings"))
            elif isinstance(result, dict) and "embedding" in result:
                emb = np.array(result["embedding"])

            if emb is not None:
                emb = emb / np.linalg.norm(emb)

                scores = cosine_similarity([emb], embeddings)[0]

                top_scores = sorted(scores, reverse=True)[:TOP_K]
                avg_score = sum(top_scores) / TOP_K

                best_idx = np.argmax(scores)

                if avg_score > THRESHOLD:
                    name = labels[best_idx]
                    last_text = f"{name} ({avg_score:.2f})"
                    last_color = (0, 255, 0)
                else:
                    last_text = f"Unknown ({avg_score:.2f})"
                    last_color = (0, 0, 255)
            else:
                last_text = "No Face"
                last_color = (0, 0, 255)

        # show last prediction
        cv2.putText(frame, last_text, (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, last_color, 2)

        frame_count += 1

    except Exception:
        cv2.putText(frame, "Error", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()