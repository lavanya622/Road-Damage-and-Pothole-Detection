
from ultralytics import YOLO
from pathlib import Path

# Existing trained model ni load cheyyi
old_model = Path(
    r"C:\Users\guntu\runs\detect\runs\road_damage_v2\weights\best.pt"
)

if not old_model.exists():
    raise FileNotFoundError(f"Model not found: {old_model}")

print("Loading existing trained model...")
model = YOLO(str(old_model))

print("Starting quick fine-tuning...")

results = model.train(
    data="data.yaml",
    epochs=3,
    imgsz=320,
    batch=1,
    device="cpu",
    workers=0,
    fraction=0.10,
    patience=2,
    optimizer="AdamW",
    lr0=0.0003,
    project="runs",
    name="road_damage_fast_v1",
    exist_ok=True,
    plots=True,
    save=True
)

best_model = Path(results.save_dir) / "weights" / "best.pt"

print("\nFine-tuning completed!")
print("New best model:", best_model)
