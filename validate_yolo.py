import os
import subprocess
from pathlib import Path

# ========== PATHS ==========
data_yaml = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\data.yaml"
weights_path = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\runs\train\people-counter32\weights\best.pt"
test_labels_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\test\labels"

# ---------------- Check labels ----------------
def check_labels(labels_folder):
    """Check that all labels are class 0."""
    for label_file in os.listdir(labels_folder):
        if label_file.endswith('.txt'):
            path = os.path.join(labels_folder, label_file)
            with open(path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts and int(parts[0]) != 0:
                        print(f"Warning: non-zero class in {path}")

check_labels(test_labels_folder)

# ---------------- Run YOLOv8 validation ----------------
# Override data.yaml temporarily to point test set as val
import yaml

with open(data_yaml, 'r') as f:
    data_cfg = yaml.safe_load(f)

# Replace val path with test images
data_cfg['val'] = str(Path(data_yaml).parent / "test" / "images")

# Save temporary YAML
temp_yaml = Path(data_yaml).parent / "data_test.yaml"
with open(temp_yaml, 'w') as f:
    yaml.dump(data_cfg, f)

# Run YOLOv8 validation
command = [
    "yolo",
    "val",
    f"model={weights_path}",
    f"data={temp_yaml}"
]

print("Running YOLOv8 validation on TEST set...")
subprocess.run(command, shell=True)
print("Validation complete!")

# Optional: remove temporary YAML
# os.remove(temp_yaml)
