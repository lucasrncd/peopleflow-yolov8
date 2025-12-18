import os
import glob
import pandas as pd
import yaml
from ultralytics import YOLO
from pathlib import Path

# ========== PATHS ==========
results_csv = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\runs\train\people-counter32\results.csv"
args_yaml = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\runs\train\people-counter32\args.yaml"

# ========== STEP 1: READ METRICS FROM CSV ==========
df = pd.read_csv(results_csv)

mean_precision = df['metrics/precision(B)'].mean()
mean_recall = df['metrics/recall(B)'].mean()
mean_map50 = df['metrics/mAP50(B)'].mean()
mean_map50_95 = df['metrics/mAP50-95(B)'].mean()

# ========== STEP 2: GET VALIDATION PATH FROM data.yaml ==========
with open(args_yaml, 'r') as f:
    args = yaml.safe_load(f)

data_yaml_path = args.get('data')

with open(data_yaml_path, 'r') as f:
    data_cfg = yaml.safe_load(f)

val_path = data_cfg.get('val')

if os.path.isfile(val_path):
    with open(val_path, 'r') as f:
        val_cfg = yaml.safe_load(f)
    val_path = val_cfg.get('val')

data_dir = os.path.dirname(data_yaml_path)
val_path = os.path.join(data_dir, val_path)
val_path = os.path.abspath(val_path)

label_dir = val_path.replace("images", "labels")
label_dir = os.path.abspath(label_dir)

# ========== STEP 3: COUNT VALIDATION IMAGES & INSTANCES ==========
image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
image_files = []
for ext in image_extensions:
    image_files.extend(glob.glob(os.path.join(val_path, ext)))
num_images = len(image_files)

instance_count = 0
label_files = glob.glob(os.path.join(label_dir, "*.txt"))
for lbl in label_files:
    with open(lbl, 'r') as f:
        instance_count += len(f.readlines())

# ========== STEP 4: PRINT CSV AVERAGE METRICS ==========
print("\n===== AVERAGE METRICS FROM TRAINING CSV =====")
print(f"{'Class':<10}{'Images':<10}{'Instances':<12}"
      f"{'P(precision)':<15}{'R(recall)':<12}{'mAP50':<10}{'mAP50-95'}")
print(f"{'all':<10}{num_images:<10}{instance_count:<12}"
      f"{mean_precision:<15.3f}{mean_recall:<12.3f}{mean_map50:<10.3f}{mean_map50_95:.3f}")

print("\nRounded values")
print(f"• Precision: {mean_precision:.4f} → {mean_precision:.3f}")
print(f"• Recall:    {mean_recall:.4f} → {mean_recall:.3f}")
print(f"• mAP50:     {mean_map50:.4f} → {mean_map50:.3f}")
print(f"• mAP50-95:  {mean_map50_95:.4f} → {mean_map50_95:.3f}")

# ========== STEP 5: VALIDATE FINAL MODEL (best.pt) ==========
best_model_path = Path(args.get('project') or os.path.join(os.path.dirname(results_csv), 'weights')) / 'best.pt'

if not best_model_path.exists():
    # fallback to results folder
    best_model_path = Path(results_csv).parent / 'weights' / 'best.pt'

print(f"\nValidating final model: {best_model_path}\n")

model = YOLO(str(best_model_path))
results = model.val(data=str(data_yaml_path), verbose=True)

# You can also extract metrics programmatically if you want
metrics = results.metrics  # dictionary with mAP, P, R, etc.
