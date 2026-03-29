import cv2
import os
import time
import numpy as np
from detector import get_face_landmarks, get_face_bbox
from utils import get_pose, align_face, dynamic_crop, preprocess
from quality import is_good, blur_score

user_name = input("Enter user name: ")

base_path = f"data/{user_name}"
os.makedirs(base_path, exist_ok=True)

poses = ["CENTER", "LEFT", "RIGHT"]
MAX_SHOTS = 5
TOP_K = 2

cap = cv2.VideoCapture(0)


# 🔥 Lighting check
def is_well_lit(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return 60 < gray.mean() < 180


# 🔥 Pose stability buffer
def is_stable_pose(history, current_pose, size=5):
    history.append(current_pose)
    if len(history) > size:
        history.pop(0)
    return history.count(current_pose) == size


def capture_best_images(pose):
    print(f"\n➡ Capturing {pose}...")

    pose_history = []

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        display = frame.copy()

        landmarks = get_face_landmarks(frame)

        if landmarks:
            aligned = align_face(frame, landmarks)
            landmarks = get_face_landmarks(aligned)

            if landmarks:
                detected_pose = get_pose(landmarks, frame.shape[1])
                stable = is_stable_pose(pose_history, detected_pose)

                face = dynamic_crop(aligned, landmarks)

                # 🔴 IMPORTANT FIX
                if face is None:
                    continue

                x1, y1, x2, y2 = get_face_bbox(frame, landmarks)

                # ✅ GOOD CONDITION
                if (detected_pose == pose and
                    stable and
                    is_good(face) and
                    is_well_lit(face)):

                    color = (0, 255, 0)
                    text = "GOOD - HOLD STILL"

                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(display, text, (30, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

                    # 🔥 non-blocking delay
                    start = time.time()
                    while time.time() - start < 0.3:
                        cv2.imshow("Capture", display)
                        cv2.waitKey(1)

                    images = []
                    scores = []

                    for _ in range(MAX_SHOTS):
                        ret, temp = cap.read()
                        if not ret:
                            continue

                        temp = cv2.flip(temp, 1)

                        lm = get_face_landmarks(temp)
                        if lm:
                            aligned_temp = align_face(temp, lm)
                            lm = get_face_landmarks(aligned_temp)

                            if lm:
                                detected_pose_temp = get_pose(lm, temp.shape[1])
                                f = dynamic_crop(aligned_temp, lm)

                                if f is None:
                                    continue

                                if (detected_pose_temp == pose and
                                    is_good(f) and
                                    is_well_lit(f)):

                                    if f.shape[0] < 80 or f.shape[1] < 80:
                                        continue

                                    # 🔥 FIX: blur BEFORE preprocess
                                    score = blur_score(f)

                                    f = preprocess(f)

                                    images.append(f)
                                    scores.append(score)

                        time.sleep(0.15)

                    if len(images) == 0:
                        continue

                    # 🔥 select best images
                    sorted_data = sorted(zip(scores, images), reverse=True)
                    best_images = [img for _, img in sorted_data[:TOP_K]]

                    # 🔒 preview
                    while True:
                        preview = (best_images[0] * 255).astype(np.uint8)

                        cv2.putText(preview, "LOCKED",
                                    (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1, (0, 255, 0), 2)

                        cv2.putText(preview,
                                    "Press Y = Accept | R = Retake",
                                    (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7, (255, 255, 255), 2)

                        cv2.imshow("Locked Image", preview)

                        key = cv2.waitKey(1) & 0xFF

                        if key == ord('y'):
                            cv2.destroyWindow("Locked Image")
                            return best_images

                        elif key == ord('r'):
                            cv2.destroyWindow("Locked Image")
                            break

                else:
                    color = (0, 0, 255)
                    text = f"Show {pose}"

                    if stable:
                        text = f"Hold {pose}"

                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(display, text, (30, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow("Capture", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            return None


# 🔁 MAIN LOOP
for pose in poses:
    while True:
        imgs = capture_best_images(pose)

        if imgs is None:
            break

        for i, img in enumerate(imgs):
            # 🔥 convert back to uint8 before saving
            img_to_save = (img * 255).astype(np.uint8)

            path = f"{base_path}/{pose}_{i}.jpg"
            cv2.imwrite(path, img_to_save)

        print(f"{pose} saved ({len(imgs)} images)")
        break


cap.release()
cv2.destroyAllWindows()

print("\n✅ All poses captured successfully!")