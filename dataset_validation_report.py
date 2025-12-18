import os
import subprocess

# ---------------- Configuration ----------------
train_images_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\train\images"
valid_images_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\valid\images"
test_images_folder  = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\test\images"

data_yaml = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\data.yaml"
weights_path = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\runs\train\people-counter2\weights\best.pt"

# ---------------- Step 1: Count images ----------------
def count_images(folder):
    return len([f for f in os.listdir(folder) if f.endswith(('.jpg', '.png', '.jpeg'))])

train_count = count_images(train_images_folder)
valid_count = count_images(valid_images_folder)
test_count  = count_images(test_images_folder)
total_count = train_count + valid_count + test_count

train_percent = (train_count / total_count) * 100
valid_percent = (valid_count / total_count) * 100
test_percent  = (test_count / total_count) * 100

print("===== Dataset Summary =====")
print(f"Train - Images: {train_count} ({train_percent:.2f}%)")
print(f"Validation - Images: {valid_count} ({valid_percent:.2f}%)")
print(f"Test - Images: {test_count} ({test_percent:.2f}%)")
print(f"Total - Images: {total_count}")
print("============================\n")

# ---------------- Step 2: Run YOLOv8 validation ----------------
command = [
    "yolo",
    "val",
    f"model={weights_path}",
    f"data={data_yaml}"
]

print("Running YOLOv8 validation...\n")
subprocess.run(command, shell=True)
print("\nValidation complete! Check 'runs/val/exp' for detailed results and confusion matrix.")
