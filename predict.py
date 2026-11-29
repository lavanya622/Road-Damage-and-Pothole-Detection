
from pathlib import Path
from ultralytics import YOLO

# Trained model path
model_path = Path(
    r"C:\Users\guntu\runs\detect\runs\road_damage_small_test\weights\best.pt"
)

# Test image folder
image_folder = Path("dataset/RDD_SPLIT/test/images")

# Check model and image folder
if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

if not image_folder.exists():
    raise FileNotFoundError(f"Image folder not found: {image_folder}")

# Select one test image
images = list(image_folder.glob("*.jpg"))

if not images:
    raise FileNotFoundError("No JPG images found!")

test_image = images[0]

# Load trained model
model = YOLO(str(model_path))

# Predict road damage
results = model.predict(
    source=str(test_image),
    imgsz=256,
    conf=0.10,
    device="cpu",
    save=True,
    project="runs",
    name="prediction_test"
)

print("Test image:", test_image)
print("Prediction completed!")
print("Results saved at:", results[0].save_dir)