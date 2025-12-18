import os

# Paths to your label folders
label_folders = [
    r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\train\labels",
    r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\valid\labels"
]

for folder in label_folders:
    if not os.path.exists(folder):
        print(f"Folder not found: {folder}")
        continue

    for file_name in os.listdir(folder):
        if file_name.endswith('.txt'):
            file_path = os.path.join(folder, file_name)

            with open(file_path, 'r') as f:
                lines = f.readlines()

            # Replace class 1 with 0
            new_lines = []
            changed = False
            for line in lines:
                parts = line.strip().split()
                if parts and parts[0] == '1':
                    parts[0] = '0'
                    changed = True
                new_lines.append(" ".join(parts))

            if changed:
                with open(file_path, 'w') as f:
                    f.write("\n".join(new_lines) + "\n")
                print(f"Fixed labels in: {file_path}")

print("All label files checked and corrected where necessary.")