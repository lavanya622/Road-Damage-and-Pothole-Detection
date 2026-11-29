
from pathlib import Path
from collections import Counter

DATASET = Path("dataset/RDD_SPLIT")

SPLITS = ["train", "val", "test"]

for split in SPLITS:

    label_dir = DATASET / split / "labels"

    counts = Counter()
    images_with_potholes = 0
    total_images = 0

    for label_file in label_dir.glob("*.txt"):

        total_images += 1
        has_pothole = False

        for line in label_file.read_text().splitlines():

            parts = line.split()

            if not parts:
                continue

            class_id = int(float(parts[0]))
            counts[class_id] += 1

            if class_id == 4:
                has_pothole = True

        if has_pothole:
            images_with_potholes += 1

    print(f"\n--- {split.upper()} ---")
    print("Total images:", total_images)
    print("Pothole boxes:", counts[4])
    print("Images containing potholes:", images_with_potholes)
    print("All class counts:", dict(counts))
