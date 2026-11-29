from ultralytics.data.utils import check_det_dataset

data = check_det_dataset("data.yaml")

print("Dataset YAML loaded successfully!")
print("Train path:", data["train"])
print("Validation path:", data["val"])
print("Test path:", data["test"])
print("Classes:", data["names"])
print("Number of classes:", data["nc"])