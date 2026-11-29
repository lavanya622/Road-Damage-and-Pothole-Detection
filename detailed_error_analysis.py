
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
from PIL import Image
import pandas as pd

# Configuration
MODEL_PATH = Path(
    r"C:\Users\guntu\runs\detect\runs\road_damage_improved\weights\best.pt"
)
DATASET_DIR = Path("dataset/RDD_SPLIT")
IMAGE_DIR = DATASET_DIR / "val_small" / "images"
LABEL_DIR = DATASET_DIR / "val_small" / "labels"

OUTPUT_DIR = Path("detailed_error_analysis")
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = {
    0: "Longitudinal",
    1: "Transverse",
    2: "Other",
    3: "Alligator",
    4: "Pothole"
}

CONFIDENCE = 0.25
IOU_THRESHOLD = 0.50

model = YOLO(str(MODEL_PATH))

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


def load_ground_truth(label_path, img_width, img_height):
    ground_truth = []

    if not label_path.exists():
        return ground_truth

    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue

        parts = line.split()
        if len(parts) != 5:
            continue

        class_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:])

        if class_id not in CLASS_NAMES:
            continue

        x1 = (cx - w / 2) * img_width
        y1 = (cy - h / 2) * img_height
        x2 = (cx + w / 2) * img_width
        y2 = (cy + h / 2) * img_height

        ground_truth.append({
            "class_id": class_id,
            "box": [x1, y1, x2, y2]
        })

    return ground_truth


image_files = sorted([
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
])[:50]

class_results = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0})
image_results = []

for image_path in image_files:
    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    with Image.open(image_path) as image:
        img_width, img_height = image.size

    gt = load_ground_truth(label_path, img_width, img_height)

    prediction = model.predict(
        source=str(image_path),
        imgsz=256,
        conf=CONFIDENCE,
        device="cpu",
        verbose=False
    )[0]

    pred = []

    if prediction.boxes is not None:
        for box in prediction.boxes:
            pred.append({
                "class_id": int(box.cls.item()),
                "box": box.xyxy[0].tolist()
            })

    matched_gt = set()
    matched_pred = set()

    # Match predictions with ground truth of the same class
    candidates = []

    for pi, p in enumerate(pred):
        for gi, g in enumerate(gt):
            if p["class_id"] == g["class_id"]:
                iou = calculate_iou(p["box"], g["box"])
                if iou >= IOU_THRESHOLD:
                    candidates.append((iou, pi, gi))

    candidates.sort(reverse=True)

    for iou, pi, gi in candidates:
        if pi not in matched_pred and gi not in matched_gt:
            matched_pred.add(pi)
            matched_gt.add(gi)

    for class_id in CLASS_NAMES:
        gt_count = sum(g["class_id"] == class_id for g in gt)
        pred_count = sum(p["class_id"] == class_id for p in pred)

        tp = sum(
            1 for pi in matched_pred
            if pred[pi]["class_id"] == class_id
        )
        fp = pred_count - tp
        fn = gt_count - tp

        class_results[class_id]["TP"] += tp
        class_results[class_id]["FP"] += fp
        class_results[class_id]["FN"] += fn

    image_results.append({
        "image": image_path.name,
        "ground_truth_objects": len(gt),
        "predicted_objects": len(pred),
        "true_positives": len(matched_gt),
        "false_positives": len(pred) - len(matched_pred),
        "false_negatives": len(gt) - len(matched_gt)
    })

# Save per-image report
pd.DataFrame(image_results).to_csv(
    OUTPUT_DIR / "image_error_report.csv", index=False
)

# Save per-class report
rows = []

for class_id, name in CLASS_NAMES.items():
    values = class_results[class_id]
    tp, fp, fn = values["TP"], values["FP"], values["FN"]

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    rows.append({
        "class": name,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4)
    })

class_df = pd.DataFrame(rows)
class_df.to_csv(OUTPUT_DIR / "class_error_report.csv", index=False)

print("\n======= DETAILED ERROR ANALYSIS =======")
print(class_df.to_string(index=False))

print("\nTotal TP:", class_df["TP"].sum())
print("Total FP:", class_df["FP"].sum())
print("Total FN:", class_df["FN"].sum())

print("\nReports saved in:", OUTPUT_DIR.resolve())
