import cv2
import os

user = input("Enter user name: ")
path = f"data/{user}"

if not os.path.exists(path):
    print("❌ User folder not found!")
    exit()

files = [f for f in os.listdir(path) if f.endswith(".jpg")]

if len(files) == 0:
    print("❌ No images found!")
    exit()

print(f"✅ Found {len(files)} images")

index = 0

while True:
    file = files[index]
    img_path = os.path.join(path, file)

    img = cv2.imread(img_path)

    if img is None:
        print(f"⚠ Could not load {file}")
        index = (index + 1) % len(files)
        continue

    display = img.copy()

    # 🔥 Show filename (pose info)
    cv2.putText(display, f"{file}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)

    cv2.putText(display,
                "N: Next | P: Previous | Q: Quit",
                (10, display.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)

    cv2.imshow("User Images Viewer", display)

    key = cv2.waitKey(0) & 0xFF

    if key == ord('n'):
        index = (index + 1) % len(files)

    elif key == ord('p'):
        index = (index - 1) % len(files)

    elif key == ord('q'):
        break

cv2.destroyAllWindows()