
from pathlib import Path
from collections import Counter

dataset = Path("dataset/RDD_SPLIT")
image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

all_classes = Counter()

for split in ["train", "val", "test"]:
    image_dir = dataset / split / "images"
    label_dir = dataset / split / "labels"

    if not image_dir.exists() or not label_dir.exists():
        print(f"\n{split}: Folder missing!")
        continue

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in image_extensions
    ]

    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    class_counts = Counter()

    for file in labels:
        for line in file.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                class_id = int(parts[0])
                class_counts[class_id] += 1
                all_classes[class_id] += 1

    print(f"\n--- {split.upper()} ---")
    print("Images:", len(images))
    print("Label files:", len(labels))
    print("Images without labels:", len(missing_labels))
    print("Labels without images:", len(missing_images))
    print("Class IDs:", dict(sorted(class_counts.items())))

print("\n--- TOTAL CLASS IDs ---")
print(dict(sorted(all_classes.items())))