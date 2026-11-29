
from pathlib import Path
import cv2
import random

DATASET = Path("dataset/RDD_SPLIT")
IMAGE_DIR = DATASET / "train" / "images"
LABEL_DIR = DATASET / "train" / "labels"

OUTPUT_DIR = Path("ground_truth_samples")
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = {
    0: "Longitudinal",
    1: "Transverse",
    2: "Other",
    3: "Alligator",
    4: "Pothole"
}

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

images = [
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in extensions
    and (LABEL_DIR / f"{p.stem}.txt").exists()
]

random.seed(42)
selected = random.sample(images, min(20, len(images)))

for image_path in selected:
    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    for line in label_path.read_text().splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])

        x1 = int((cx - bw / 2) * width)
        y1 = int((cy - bh / 2) * height)
        x2 = int((cx + bw / 2) * width)
        y2 = int((cy + bh / 2) * height)

        name = CLASS_NAMES.get(class_id, f"Unknown {class_id}")

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            name,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{image_path.stem}_gt.jpg"),
        image
    )

print("Ground truth visualization completed!")
print("Images saved:", OUTPUT_DIR.resolve())
print("Total images:", len(selected))
