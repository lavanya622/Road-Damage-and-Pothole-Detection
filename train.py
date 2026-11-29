
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.train(
    data="data_small.yaml",
    epochs=5,
    imgsz=256,
    batch=1,
    device="cpu",
    workers=0,
    fraction=0.05,
    project="runs",
    name="road_damage_improved",
    exist_ok=True
)

print("Improved training completed!")
