
from pathlib import Path
from ultralytics import YOLO
import pandas as pd

# 1. Load trained model
MODEL_PATH = Path(
    r"C:\Users\guntu\runs\detect\runs\road_damage_improved\weights\best.pt"
)

model = YOLO(str(MODEL_PATH))

# 2. Validation images
IMAGE_DIR = Path("dataset/RDD_SPLIT/val_small/images")

# 3. Output folder
OUTPUT_DIR = Path("error_analysis")
OUTPUT_DIR.mkdir(exist_ok=True)

# 4. Select up to 50 validation images
image_files = sorted([
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
])[:50]

print("Images selected:", len(image_files))

# 5. Run predictions and save visual results
records = []

for image_path in image_files:
    results = model.predict(
        source=str(image_path),
        imgsz=256,
        conf=0.25,
        device="cpu",
        verbose=False
    )

    result = results[0]
    boxes = result.boxes

    detection_count = len(boxes) if boxes is not None else 0

    records.append({
        "image": image_path.name,
        "detections": detection_count
    })

    # Save annotated prediction image
    output_path = OUTPUT_DIR / f"{image_path.stem}_prediction.jpg"
    result.save(filename=str(output_path))

# 6. Save prediction summary
df = pd.DataFrame(records)
df.to_csv(OUTPUT_DIR / "prediction_summary.csv", index=False)

print("\n========== ERROR ANALYSIS SUMMARY ==========")
print("Total images:", len(df))
print("Images with detections:", (df["detections"] > 0).sum())
print("Images without detections:", (df["detections"] == 0).sum())
print("Average detections:", round(df["detections"].mean(), 2))

print("\nResults saved in:", OUTPUT_DIR.resolve())