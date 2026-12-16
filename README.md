# 🚶 PeopleFlow: YOLOv8-Based Smart Vision Entry & Exit Detection System

![Python](https://img.shields.io/badge/Python_3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
[![Research Paper](https://img.shields.io/badge/Research_Paper-Google_Drive-4285F4?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/11mPU8WNEtQtlRz989vHh3-Ji_C12Qa4C/view?usp=sharing)

An automated computer vision and foot-traffic analytics system built with **Python 3.10, YOLOv8, ByteTrack, OpenCV, and NumPy** that detects, tracks, and classifies human entry and exit events in real time while filtering out false counts caused by doorway loitering.

📄 **[Read the Full Research Paper](https://drive.google.com/file/d/11mPU8WNEtQtlRz989vHh3-Ji_C12Qa4C/view?usp=sharing)**

---

## 🚀 Overview

Traditional threshold-based people counters frequently misfire when individuals pause, turn back, or linger near entryways. **PeopleFlow** solves this by combining anchor-free object detection (**YOLOv8**), persistent multi-object ID tracking (**ByteTrack**), and **dual-line vector crossing logic**—backed by end-to-end Python automation scripts for dataset preprocessing, PyTorch model training, and real-time inference orchestration.

---

## 📊 Model Performance

Evaluated on a custom **2,242-image annotated dataset** curated via Roboflow across varying lighting conditions and physical layouts:

| Metric | Score |
| :--- | :---: |
| **Precision** | **95.3%** |
| **Recall** | **92.8%** |
| **mAP@50** | **96.9%** |

---

## ✨ Key Features

- **Dual-Line Vector Crossing Logic:** Uses OpenCV and NumPy vector calculations across two virtual boundary lines to accurately verify directional movement (`Entry` vs. `Exit`) and eliminate false positives from doorway loitering.
- **Persistent Multi-Object Tracking:** Integrates **ByteTrack** to maintain stable, unique subject IDs across consecutive frames, preventing duplicate counts under occlusion or shifting lighting.
- **End-to-End Python Automation Pipeline:** Automates dataset preprocessing, PyTorch training execution, and standalone real-time video inference without manual intervention.
- **Custom-Trained YOLOv8 Detector:** Trained specifically on 2,242 annotated doorway and indoor pedestrian samples for reliable person detection.

---

## 🛠️ Tech Stack

- **Core Language:** Python 3.10
- **Deep Learning & Detection:** YOLOv8 (Ultralytics), PyTorch
- **Multi-Object Tracking:** ByteTrack
- **Computer Vision & Vector Math:** OpenCV, NumPy
- **Dataset Curation:** Roboflow

---

## 📚 Documentation

- **Full Research Paper:** [PeopleFlow: YOLOv8-Based Smart Vision Entry & Exit Detection System (PDF)](https://drive.google.com/file/d/11mPU8WNEtQtlRz989vHh3-Ji_C12Qa4C/view?usp=sharing)

---
