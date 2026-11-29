
from pathlib import Path
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------
# 1. Configuration
# -------------------------------
DATASET_DIR = Path("dataset/RDD_SPLIT")
OUTPUT_DIR = Path("eda_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = {
    0: "Longitudinal",
    1: "Transverse",
    2: "Other",
    3: "Alligator",
    4: "Pothole"
}

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

class_counts = Counter()
split_counts = Counter()
bbox_records = []
issues = []

total_images = 0
total_objects = 0

# -------------------------------
# 2. Dataset inspection
# -------------------------------
for split in SPLITS:
    image_dir = DATASET_DIR / split / "images"
    label_dir = DATASET_DIR / split / "labels"

    if not image_dir.exists() or not label_dir.exists():
        issues.append(f"{split}: images or labels folder missing")
        continue

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    image_stems = {p.stem for p in images}
    label_files = list(label_dir.glob("*.txt"))
    label_stems = {p.stem for p in label_files}

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    issues.append(
        f"{split}: {len(missing_labels)} images without labels; "
        f"{len(missing_images)} labels without images"
    )

    total_images += len(images)
    split_counts[split] = len(images)

    for label_file in label_files:
        if label_file.stem not in image_stems:
            continue

        try:
            lines = label_file.read_text(encoding="utf-8").splitlines()
        except Exception as error:
            issues.append(f"{label_file}: cannot read ({error})")
            continue

        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                issues.append(
                    f"{label_file}:{line_number}: expected 5 values"
                )
                continue

            try:
                class_id = int(parts[0])
                cx, cy, width, height = map(float, parts[1:])
            except ValueError:
                issues.append(
                    f"{label_file}:{line_number}: invalid numeric value"
                )
                continue

            if class_id not in CLASS_NAMES:
                issues.append(
                    f"{label_file}:{line_number}: invalid class ID {class_id}"
                )
                continue

            if not all(0 <= v <= 1 for v in [cx, cy, width, height]):
                issues.append(
                    f"{label_file}:{line_number}: bbox outside normalized range"
                )
                continue

            if width <= 0 or height <= 0:
                issues.append(
                    f"{label_file}:{line_number}: zero/negative bbox size"
                )
                continue

            class_counts[class_id] += 1
            total_objects += 1

            bbox_records.append({
                "split": split,
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "width": width,
                "height": height,
                "area": width * height
            })

# -------------------------------
# 3. Print summary
# -------------------------------
print("\n========== DATASET SUMMARY ==========")
print("Total images:", total_images)
print("Total valid objects:", total_objects)

print("\n========== SPLIT SUMMARY ==========")
for split, count in split_counts.items():
    print(f"{split}: {count} images")

print("\n========== CLASS DISTRIBUTION ==========")
for class_id, name in CLASS_NAMES.items():
    print(f"{name}: {class_counts[class_id]}")

print("\n========== DATA QUALITY ISSUES ==========")
for issue in issues:
    print("-", issue)

# -------------------------------
# 4. Save CSV reports
# -------------------------------
class_df = pd.DataFrame([
    {
        "class_id": class_id,
        "class_name": name,
        "object_count": class_counts[class_id]
    }
    for class_id, name in CLASS_NAMES.items()
])

class_df.to_csv(
    OUTPUT_DIR / "class_distribution.csv",
    index=False
)

bbox_df = pd.DataFrame(bbox_records)

if not bbox_df.empty:
    bbox_df.to_csv(
        OUTPUT_DIR / "bbox_statistics.csv",
        index=False
    )

# -------------------------------
# 5. Class distribution chart
# -------------------------------
plt.figure(figsize=(10, 5))
plt.bar(class_df["class_name"], class_df["object_count"])
plt.title("Road Damage Class Distribution")
plt.xlabel("Damage Class")
plt.ylabel("Number of Objects")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "class_distribution.png")
plt.close()

# -------------------------------
# 6. Bounding box area chart
# -------------------------------
if not bbox_df.empty:
    plt.figure(figsize=(9, 5))
    plt.hist(bbox_df["area"], bins=30)
    plt.title("Bounding Box Area Distribution")
    plt.xlabel("Normalized Bounding Box Area")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "bbox_area_distribution.png")
    plt.close()

print("\nEDA completed!")
print("Reports saved inside:", OUTPUT_DIR.resolve())
