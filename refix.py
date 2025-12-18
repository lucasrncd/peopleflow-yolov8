import os
import shutil
import random

# ---------------- Configuration ----------------
train_images_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\train\images"
train_labels_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\train\labels"

valid_images_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\valid\images"
valid_labels_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\valid\labels"

test_images_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\test\images"
test_labels_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\test\labels"

valid_ratio = 0.15  # 15% for validation
test_ratio = 0.05   # 5% for test

# ---------------- Step 0: Prepare folders ----------------
for folder in [valid_images_folder, valid_labels_folder, test_images_folder, test_labels_folder]:
    if os.path.exists(folder):
        shutil.rmtree(folder)  # delete existing folder
    os.makedirs(folder, exist_ok=True)

# ---------------- Step 1: List all training images ----------------
train_images = [f for f in os.listdir(train_images_folder) if f.endswith(('.jpg', '.png', '.jpeg'))]
train_labels = [f for f in os.listdir(train_labels_folder) if f.endswith('.txt')]

print(f"Total training images: {len(train_images)}")
print(f"Total training labels: {len(train_labels)}")

# ---------------- Step 2: Calculate numbers ----------------
num_val = int(len(train_images) * valid_ratio)
num_test = int(len(train_images) * test_ratio)

print(f"Images to move to validation: {num_val}")
print(f"Images to move to test: {num_test}")

# ---------------- Step 3: Randomly select images ----------------
remaining_images = train_images.copy()
val_images = random.sample(remaining_images, num_val)
remaining_images = list(set(remaining_images) - set(val_images))
test_images = random.sample(remaining_images, num_test)
train_images_final = list(set(remaining_images) - set(test_images))

# ---------------- Step 4: Copy files ----------------
def copy_files(image_list, src_img_folder, src_lbl_folder, dst_img_folder, dst_lbl_folder):
    for img_file in image_list:
        label_file = os.path.splitext(img_file)[0] + '.txt'

        shutil.copy(os.path.join(src_img_folder, img_file), os.path.join(dst_img_folder, img_file))

        label_path = os.path.join(src_lbl_folder, label_file)
        if os.path.exists(label_path):
            shutil.copy(label_path, os.path.join(dst_lbl_folder, label_file))
        else:
            print(f"Warning: Label missing for {img_file}")

# Copy validation
copy_files(val_images, train_images_folder, train_labels_folder, valid_images_folder, valid_labels_folder)
# Copy test
copy_files(test_images, train_images_folder, train_labels_folder, test_images_folder, test_labels_folder)

print(f"Final split summary:")
print(f"Training images: {len(train_images_final)}")
print(f"Validation images: {len(val_images)}")
print(f"Test images: {len(test_images)}")