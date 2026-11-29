
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = Path(
    r"C:\Users\guntu\runs\detect\runs\road_damage_v2\weights\best.pt"
)

print("Loading trained model...")

model = YOLO(str(MODEL_PATH))

print("Exporting to ONNX...")

onnx_path = model.export(
    format="onnx",
    imgsz=320,
    batch=1,
    dynamic=False,
    simplify=False,
    opset=12
)

print("\nONNX export completed!")
print("ONNX model:", onnx_path)
print("File exists:", Path(onnx_path).exists())
