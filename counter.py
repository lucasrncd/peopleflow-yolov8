import os

# Paths
train_images_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\train\images"
train_labels_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\train\labels"

valid_images_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\valid\images"
valid_labels_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\valid\labels"

test_images_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\test\images"
test_labels_folder = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\test\labels"

# Function to count images and labels
def count_images_labels(images_folder, labels_folder):
    images = [f for f in os.listdir(images_folder) if f.endswith(('.jpg', '.png', '.jpeg'))]
    labels = [f for f in os.listdir(labels_folder) if f.endswith('.txt')]
    return len(images), len(labels)

train_count = count_images_labels(train_images_folder, train_labels_folder)
valid_count = count_images_labels(valid_images_folder, valid_labels_folder)
test_count = count_images_labels(test_images_folder, test_labels_folder)

print("Dataset Summary:")
print(f"Train - Images: {train_count[0]}, Labels: {train_count[1]}")
print(f"Validation - Images: {valid_count[0]}, Labels: {valid_count[1]}")
print(f"Test - Images: {test_count[0]}, Labels: {test_count[1]}")
total_images = train_count[0] + valid_count[0] + test_count[0]
total_labels = train_count[1] + valid_count[1] + test_count[1]
print(f"Total - Images: {total_images}, Labels: {total_labels}")
