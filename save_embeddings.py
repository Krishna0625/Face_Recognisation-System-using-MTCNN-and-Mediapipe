import os
import cv2
import numpy as np
from deepface import DeepFace

# 🔹 Input user
user_name = input("Enter user name: ")
path = f"data/{user_name}"

if not os.path.exists(path):
    print("❌ User folder not found!")
    exit()

embeddings = []
labels = []

# 🔹 Get all images
files = [f for f in os.listdir(path) if f.endswith(".jpg")]

print(f"📸 Processing {len(files)} images...")

for file in files:
    img_path = os.path.join(path, file)

    try:
        # 🔹 Read image
        img = cv2.imread(img_path)

        if img is None:
            print(f"⚠ Could not read {file}")
            continue

        # 🔹 Resize (optional but good practice)
        img = cv2.resize(img, (160, 160))

        # 🔥 Generate embedding (IMPORTANT FIX HERE)
        result = DeepFace.represent(
            img_path=img_path,   # ✅ use path (more stable)
            model_name="Facenet",
            enforce_detection=False
        )

        # 🔥 Handle ALL possible output formats
        if isinstance(result, list) and len(result) > 0:
            emb = np.array(result[0]["embedding"])

        elif isinstance(result, dict) and "embedding" in result:
            emb = np.array(result["embedding"])

        else:
            print(f"❌ Invalid result format: {file}")
            continue

        # 🔥 Normalize embedding (VERY IMPORTANT)
        emb = emb / np.linalg.norm(emb)

        embeddings.append(emb)
        labels.append(user_name)

        print(f"✅ Processed {file}")

    except Exception as e:
        print(f"❌ Error {file}: {e}")

# 🔹 Final check
if len(embeddings) == 0:
    print("❌ No embeddings created!")
    exit()

# 🔹 Save embeddings
np.save(f"{path}/embeddings.npy", np.array(embeddings))
np.save(f"{path}/labels.npy", np.array(labels))

print("✅ Embeddings saved successfully!")