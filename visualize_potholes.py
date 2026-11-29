
from pathlib import Path
import cv2
import random
import matplotlib.pyplot as plt

IMAGE_DIR = Path("dataset/RDD_SPLIT/train/images")
LABEL_DIR = Path("dataset/RDD_SPLIT/train/labels")

CLASS_NAMES = {
    0: "Longitudinal",
    1: "Transverse",
    2: "Other",
    3: "Alligator",
    4: "Pothole"
}

random.seed(42)

# Find images containing class ID 4
pothole_files = []

for label_file in LABEL_DIR.glob("*.txt"):

    lines = label_file.read_text().splitlines()

    if any(line.split() and line.split()[0] == "4" for line in lines):
        image_file = IMAGE_DIR / (label_file.stem + ".jpg")

        if image_file.exists():
            pothole_files.append((image_file, label_file))

if not pothole_files:
    print("No pothole images found. Check image extensions and paths.")
    raise SystemExit

samples = random.sample(
    pothole_files,
    min(12, len(pothole_files))
)

fig, axes = plt.subplots(3, 4, figsize=(18, 12))
axes = axes.flatten()

for ax, (image_file, label_file) in zip(axes, samples):

    image = cv2.imread(str(image_file))

    if image is None:
        ax.set_title("Image could not be read")
        ax.axis("off")
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    for line in label_file.read_text().splitlines():

        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(float(parts[0]))
        x_center, y_center, box_width, box_height = map(float, parts[1:])

        x1 = int((x_center - box_width / 2) * width)
        y1 = int((y_center - box_height / 2) * height)
        x2 = int((x_center + box_width / 2) * width)
        y2 = int((y_center + box_height / 2) * height)

        color = (255, 50, 50) if class_id == 4 else (50, 220, 100)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        label = CLASS_NAMES.get(class_id, str(class_id))

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 7, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    ax.imshow(image)
    ax.set_title(image_file.name, fontsize=8)
    ax.axis("off")

for ax in axes[len(samples):]:
    ax.axis("off")

plt.tight_layout()

output_file = "pothole_label_samples.jpg"
plt.savefig(output_file, dpi=150)
plt.show()

print(f"Saved visualization: {output_file}")
