
from pathlib import Path
import random
import shutil

source_images = Path("dataset/RDD_SPLIT/val/images")
source_labels = Path("dataset/RDD_SPLIT/val/labels")

target_images = Path("dataset/RDD_SPLIT/val_small/images")
target_labels = Path("dataset/RDD_SPLIT/val_small/labels")

target_images.mkdir(parents=True, exist_ok=True)
target_labels.mkdir(parents=True, exist_ok=True)

images = list(source_images.glob("*"))
random.seed(42)
selected_images = random.sample(images, min(200, len(images)))

for image in selected_images:
    label = source_labels / (image.stem + ".txt")

    if label.exists():
        shutil.copy2(image, target_images / image.name)
        shutil.copy2(label, target_labels / label.name)

print("Small validation dataset created!")
print("Images copied:", len(list(target_images.glob("*"))))
