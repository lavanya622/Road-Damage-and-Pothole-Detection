
from pathlib import Path
from ultralytics import YOLO
from collections import Counter
import random
import cv2

# Project paths
MODEL_PATH = Path(
    r"C:\Users\guntu\runs\detect\runs\road_damage_v2\weights\best.pt"
)

IMAGE_DIR = Path("dataset/RDD_SPLIT/val/images")
LABEL_DIR = Path("dataset/RDD_SPLIT/val/labels")

CONFIDENCE = 0.05
IMAGE_SIZE = 640
IOU_THRESHOLD = 0.50
SAMPLE_SIZE = 50

random.seed(42)

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0

# Find validation images containing potholes
samples = []

for label_file in LABEL_DIR.glob("*.txt"):

    lines = label_file.read_text().splitlines()

    if not any(
        line.split() and int(float(line.split()[0])) == 4
        for line in lines
    ):
        continue

    image_file = None

    for extension in [".jpg", ".jpeg", ".png"]:
        candidate = IMAGE_DIR / (label_file.stem + extension)

        if candidate.exists():
            image_file = candidate
            break

    if image_file:
        samples.append((image_file, label_file))

if not samples:
    raise RuntimeError("No pothole validation images found.")

samples = random.sample(samples, min(SAMPLE_SIZE, len(samples)))

print("Images selected:", len(samples))

model = YOLO(str(MODEL_PATH))

TP = 0
FP = 0
FN = 0

for image_file, label_file in samples:

    image = cv2.imread(str(image_file))

    if image is None:
        continue

    height, width = image.shape[:2]

    ground_truth = []

    for line in label_file.read_text().splitlines():

        parts = line.split()

        if len(parts) != 5 or int(float(parts[0])) != 4:
            continue

        xc, yc, bw, bh = map(float, parts[1:])

        ground_truth.append([
            (xc - bw / 2) * width,
            (yc - bh / 2) * height,
            (xc + bw / 2) * width,
            (yc + bh / 2) * height
        ])

    result = model.predict(
        source=str(image_file),
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        device="cpu",
        verbose=False
    )[0]

    predictions = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls.item())

            if class_id == 4:
                predictions.append(
                    box.xyxy[0].cpu().numpy().tolist()
                )

    # Match predictions to ground-truth boxes
    matched_gt = set()

    pairs = []

    for pred_index, pred in enumerate(predictions):

        for gt_index, gt in enumerate(ground_truth):

            iou = calculate_iou(pred, gt)

            if iou >= IOU_THRESHOLD:
                pairs.append((iou, pred_index, gt_index))

    pairs.sort(reverse=True)

    matched_pred = set()

    for iou, pred_index, gt_index in pairs:

        if pred_index not in matched_pred and gt_index not in matched_gt:

            matched_pred.add(pred_index)
            matched_gt.add(gt_index)

    image_tp = len(matched_pred)
    image_fp = len(predictions) - image_tp
    image_fn = len(ground_truth) - len(matched_gt)

    TP += image_tp
    FP += image_fp
    FN += image_fn

    print(
        f"{image_file.name}: "
        f"GT={len(ground_truth)}, "
        f"Predicted={len(predictions)}, "
        f"TP={image_tp}, FP={image_fp}, FN={image_fn}"
    )

precision = TP / (TP + FP) if TP + FP else 0
recall = TP / (TP + FN) if TP + FN else 0

print("\n========== POTHOLE EVALUATION ==========")
print("True Positives:", TP)
print("False Positives:", FP)
print("False Negatives:", FN)
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"Precision (%): {precision * 100:.2f}")
print(f"Recall (%): {recall * 100:.2f}")
print("========================================")