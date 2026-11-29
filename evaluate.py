
from ultralytics import YOLO
from pathlib import Path

# Load trained model
model_path = Path(
    r"C:\Users\guntu\runs\detect\runs\road_damage_improved\weights\best.pt"
)

model = YOLO(str(model_path))

print("Starting Model Evaluation...")

# Evaluate on the 200-image validation dataset
results = model.val(
    data="data_small.yaml",
    split="val",
    imgsz=256,
    batch=1,
    device="cpu",
    workers=0,
    plots=True,
    project="runs",
    name="road_damage_evaluation",
    exist_ok=True
)

print("\n========== MODEL EVALUATION RESULTS ==========")

print("Precision:", results.box.mp)
print("Recall:", results.box.mr)
print("mAP50:", results.box.map50)
print("mAP50-95:", results.box.map)

print("\nEvaluation completed!")
print("Check the runs folder for evaluation graphs.")