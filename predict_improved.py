
from ultralytics import YOLO

model = YOLO(
    r"C:\Users\guntu\runs\detect\runs\road_damage_improved\weights\best.pt"
)

model.predict(
    source="dataset/RDD_SPLIT/test/images/China_Drone_000008.jpg",
    imgsz=256,
    conf=0.10,
    device="cpu",
    save=True,
    project="runs",
    name="improved_prediction"
)

print("Improved model prediction completed!")
