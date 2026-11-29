
from ultralytics import YOLO
from pathlib import Path

model = YOLO(
    r"C:\Users\guntu\runs\detect\runs\road_damage_improved\weights\best.pt"
)

video_path = Path("road_video.mp4")

if not video_path.exists():
    print("road_video.mp4 file not found!")
else:
    model.predict(
        source=str(video_path),
        imgsz=256,
        conf=0.10,
        device="cpu",
        save=True,
        project="runs",
        name="improved_video_prediction"
    )

    print("Improved video prediction completed!")
