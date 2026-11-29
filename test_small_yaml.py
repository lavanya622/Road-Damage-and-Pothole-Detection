
from ultralytics.data.utils import check_det_dataset

data = check_det_dataset("data_small.yaml")

print("Dataset loaded successfully!")
print("Number of classes:", data["nc"])
print("Validation path:", data["val"])
