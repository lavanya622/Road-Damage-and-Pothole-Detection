
from ultralytics import YOLO

model = YOLO(
    r"C:\Users\guntu\runs\detect\runs\road_damage_fast_v1\weights\best.pt"
)

results = model.predict(
    source=r"C:\PATH\TO\YOUR\VIDEO.mp4",
    imgsz=320,
    conf=0.10,
    device="cpu",
    save=True
)

print("Video testing completed!")
print("Check the runs/detect folder for output.")
