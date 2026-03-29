# Face_Recognisation System using MTCNN and Mediapipe

Author: Krishna Chandra Pavuluri
Email: krishnapavuluri256@gmail.com

This repository implements a face enrollment and recognition system using MediaPipe for landmark detection and FaceNet (via DeepFace) for embeddings. It includes utilities for capture, image quality checks, embedding generation and real-time recognition.

Structure
- `main.py` — capture and enrollment UI
- `save_embeddings.py` — generate and save normalized embeddings per-user
- `recognisation.py` — realtime recognition (uses preloaded Facenet now)
- `detector.py`, `utils.py`, `quality.py` — helper modules
- `data/` — per-user folders with images and embeddings

Usage
1. Create a virtual environment and install requirements from `requirements.txt`.
2. Run `main.py` to capture images per user.
3. Run `save_embeddings.py` to create `embeddings.npy` and `labels.npy`.
4. Run `recognisation.py` for realtime recognition.

Notes
- `data/` is excluded from git by default to avoid committing images/embeddings.
- For production, consider using FAISS/Annoy for large galleries and a GPU-enabled environment for performance.
