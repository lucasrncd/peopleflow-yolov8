#!/usr/bin/env python3
"""
PeopleFlow GUI — Modern Design with Dual Line Counting
How to run:
  1) pip install ultralytics opencv-python PyQt5 numpy
  2) python PeopleFlow_modern.py
"""

import sys
import time
import threading
import os
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO
from PyQt5 import QtCore, QtGui, QtWidgets


# ---------------- Geometry / Helpers ----------------
def side_of_line(p, a, b):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def center_of_bbox(xyxy):
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


# ---------------- Custom Widgets ----------------
class ModernButton(QtWidgets.QPushButton):
    def __init__(self, text, color="#2196F3", hover_color="#1976D2"):
        super().__init__(text)
        self.color = color
        self.hover_color = hover_color
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: {color};
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 24px;
                font-size: 14px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {hover_color};
            }}
            QPushButton:pressed {{
                background-color: #0D47A1;
            }}
            QPushButton:disabled {{
                background-color: #BDBDBD;
                color: #757575;
            }}
        """)


class StatCard(QtWidgets.QFrame):
    def __init__(self, title, value, color):
        super().__init__()
        self.setStyleSheet(f"""
            QFrame {{
                background-color: white;
                border-radius: 12px;
                border-left: 5px solid {color};
                padding: 15px;
            }}
        """)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(20, 15, 20, 15)

        self.title_label = QtWidgets.QLabel(title)
        self.title_label.setStyleSheet("""
            QLabel {
                color: #757575;
                font-size: 14px;
                font-weight: bold;
                text-transform: uppercase;
            }
        """)

        self.value_label = QtWidgets.QLabel(str(value))
        self.value_label.setStyleSheet(f"""
            QLabel {{
                color: {color};
                font-size: 48px;
                font-weight: bold;
            }}
        """)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

    def update_value(self, value):
        self.value_label.setText(str(value))


# ---------------- Main App ----------------
class PeopleFlowApp(QtWidgets.QWidget):
    update_entry_signal = QtCore.pyqtSignal(int)
    update_exit_signal = QtCore.pyqtSignal(int)
    update_frame_signal = QtCore.pyqtSignal(np.ndarray)
    update_status_signal = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PeopleFlow Analytics System")

        # Set fullscreen
        self.showMaximized()

        # Set application style
        self.setStyleSheet("""
            QWidget {
                background-color: #F5F7FA;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QLabel {
                color: #2C3E50;
            }
            QLineEdit {
                background-color: white;
                border: 2px solid #E0E0E0;
                border-radius: 8px;
                padding: 10px;
                font-size: 13px;
            }
            QLineEdit:focus {
                border: 2px solid #2196F3;
            }
            QCheckBox {
                spacing: 8px;
                font-size: 13px;
            }
            QCheckBox::indicator {
                width: 20px;
                height: 20px;
                border-radius: 4px;
                border: 2px solid #BDBDBD;
            }
            QCheckBox::indicator:checked {
                background-color: #2196F3;
                border: 2px solid #2196F3;
            }
            QTableWidget {
                background-color: white;
                border: none;
                border-radius: 8px;
                gridline-color: #E0E0E0;
            }
            QHeaderView::section {
                background-color: #ECEFF1;
                padding: 8px;
                border: none;
                font-weight: bold;
                color: #546E7A;
            }
            QTableWidget::item {
                padding: 5px;
            }
        """)

        self.default_model = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\runs\train\people-counter32\weights\best.pt"

        # State
        self.model = None
        self.video_path = None
        self.capture = None
        self.thread = None
        self.stop_flag = False

        # Counting
        self.counts = defaultdict(int)
        self.person_state = defaultdict(dict)

        # Lines
        self.line1 = None
        self.line2 = None
        self.setting_line = None
        self.temp_points = []

        # Save options
        self.save_output = False
        self.save_path = None
        self.writer = None

        # Connect signals
        self.update_entry_signal.connect(self.entry_card_update)
        self.update_exit_signal.connect(self.exit_card_update)
        self.update_frame_signal.connect(self.display_frame)
        self.update_status_signal.connect(self.update_status_text)

        self._build_ui()

    def _build_ui(self):
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(20, 20, 20, 20)

        # Header with branding
        header_frame = QtWidgets.QFrame()
        header_frame.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #1976D2, stop:1 #2196F3);
                border-radius: 12px;
                padding: 15px;
            }
        """)
        header_layout = QtWidgets.QHBoxLayout(header_frame)

        header = QtWidgets.QLabel("PeopleFlow")
        header.setStyleSheet("""
            QLabel {
                color: white;
                font-size: 36px;
                font-weight: bold;
                padding: 10px;
            }
        """)
        header_layout.addWidget(header)

        # Stats in header
        self.entry_card = StatCard("ENTRY", "0", "#4CAF50")
        self.exit_card = StatCard("EXIT", "0", "#F44336")

        header_layout.addStretch()
        header_layout.addWidget(self.entry_card)
        header_layout.addWidget(self.exit_card)

        main_layout.addWidget(header_frame)

        # Content area
        content = QtWidgets.QHBoxLayout()
        content.setSpacing(15)

        # Left Panel
        left_panel = self._create_left_panel()
        content.addWidget(left_panel, 0)

        # Right Panel (Video)
        right_panel = self._create_right_panel()
        content.addWidget(right_panel, 1)

        main_layout.addLayout(content)

    def _create_left_panel(self):
        panel = QtWidgets.QFrame()
        panel.setStyleSheet("""
            QFrame {
                background-color: white;
                border-radius: 16px;
            }
        """)
        panel.setFixedWidth(380)

        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        # Model Configuration Section
        model_label = QtWidgets.QLabel("Model Configuration")
        model_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #37474F;")
        layout.addWidget(model_label)

        self.model_input = QtWidgets.QLineEdit(self.default_model)
        self.model_input.setPlaceholderText("Path to model file (.pt)")
        layout.addWidget(self.model_input)

        self.upload_btn = ModernButton("📁 Upload Video", "#2196F3", "#1976D2")
        self.upload_btn.clicked.connect(self.on_upload)
        layout.addWidget(self.upload_btn)

        # Separator
        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.HLine)
        sep.setStyleSheet("background-color: #E0E0E0; max-height: 2px;")
        layout.addWidget(sep)

        # Line Configuration Section
        line_label = QtWidgets.QLabel("Line Configuration")
        line_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #37474F;")
        layout.addWidget(line_label)

        line_buttons = QtWidgets.QHBoxLayout()
        line_buttons.setSpacing(10)

        self.set_line1_btn = ModernButton("Set Line 1", "#1E88E5", "#1565C0")
        self.set_line1_btn.clicked.connect(lambda: self.start_setting(1))

        self.set_line2_btn = ModernButton("Set Line 2", "#E53935", "#C62828")
        self.set_line2_btn.clicked.connect(lambda: self.start_setting(2))

        line_buttons.addWidget(self.set_line1_btn)
        line_buttons.addWidget(self.set_line2_btn)
        layout.addLayout(line_buttons)

        # Coordinates Table
        coord_label = QtWidgets.QLabel("Coordinates")
        coord_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #546E7A; margin-top: 10px;")
        layout.addWidget(coord_label)

        self.coord_table = QtWidgets.QTableWidget(4, 2)
        self.coord_table.setHorizontalHeaderLabels(["X", "Y"])
        self.coord_table.setVerticalHeaderLabels(["Line1 P1", "Line1 P2", "Line2 P1", "Line2 P2"])
        self.coord_table.setMaximumHeight(160)
        self.coord_table.horizontalHeader().setStretchLastSection(True)
        self.coord_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        layout.addWidget(self.coord_table)

        self.reset_btn = ModernButton("🔄 Reset Lines", "#FF9800", "#F57C00")
        self.reset_btn.clicked.connect(self.reset_lines)
        layout.addWidget(self.reset_btn)

        # Separator
        sep2 = QtWidgets.QFrame()
        sep2.setFrameShape(QtWidgets.QFrame.HLine)
        sep2.setStyleSheet("background-color: #E0E0E0; max-height: 2px;")
        layout.addWidget(sep2)

        # Output Options Section
        output_label = QtWidgets.QLabel("Output Options")
        output_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #37474F;")
        layout.addWidget(output_label)

        self.save_chk = QtWidgets.QCheckBox("Save annotated output")
        self.save_chk.stateChanged.connect(self.on_save_toggle)
        layout.addWidget(self.save_chk)

        self.save_picker = ModernButton("💾 Choose Save Location", "#9C27B0", "#7B1FA2")
        self.save_picker.clicked.connect(self.choose_save_path)
        self.save_picker.setEnabled(False)
        layout.addWidget(self.save_picker)

        # Separator
        sep3 = QtWidgets.QFrame()
        sep3.setFrameShape(QtWidgets.QFrame.HLine)
        sep3.setStyleSheet("background-color: #E0E0E0; max-height: 2px;")
        layout.addWidget(sep3)

        # Action Buttons
        action_layout = QtWidgets.QHBoxLayout()
        action_layout.setSpacing(10)

        self.submit_btn = ModernButton("▶ RUN", "#4CAF50", "#388E3C")
        self.submit_btn.clicked.connect(self.on_submit)

        self.cancel_btn = ModernButton("⏹ STOP", "#F44336", "#D32F2F")
        self.cancel_btn.clicked.connect(self.on_cancel)

        action_layout.addWidget(self.submit_btn)
        action_layout.addWidget(self.cancel_btn)
        layout.addLayout(action_layout)

        self.reset_counts_btn = ModernButton("🔄 Reset Counts", "#607D8B", "#455A64")
        self.reset_counts_btn.clicked.connect(self.reset_counts)
        layout.addWidget(self.reset_counts_btn)

        # Status
        self.status_label = QtWidgets.QLabel("Status: Ready")
        self.status_label.setStyleSheet("""
            QLabel {
                background-color: #E3F2FD;
                color: #1976D2;
                padding: 12px;
                border-radius: 8px;
                font-weight: bold;
                font-size: 13px;
            }
        """)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        layout.addStretch()
        return panel

    def _create_right_panel(self):
        panel = QtWidgets.QFrame()
        panel.setStyleSheet("""
            QFrame {
                background-color: white;
                border-radius: 16px;
            }
        """)

        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 20)

        video_label_header = QtWidgets.QLabel("Video Preview")
        video_label_header.setStyleSheet("font-size: 18px; font-weight: bold; color: #37474F;")
        layout.addWidget(video_label_header)

        self.video_label = QtWidgets.QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("""
            QLabel {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #263238, stop:1 #37474F);
                border: 3px solid #E0E0E0;
                border-radius: 12px;
            }
        """)
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        self.video_label.mousePressEvent = self.on_preview_click
        self.video_label.setScaledContents(False)

        layout.addWidget(self.video_label, 1)
        return panel

    # ---------------- Signal Handlers ----------------
    def entry_card_update(self, value):
        self.entry_card.update_value(value)

    def exit_card_update(self, value):
        self.exit_card.update_value(value)

    def display_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg)
        scaled_pix = pix.scaled(self.video_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled_pix)

    def update_status_text(self, text):
        self.status_label.setText(text)

    # ---------------- GUI Handlers ----------------
    def on_upload(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select video file", "", "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        if not path:
            return
        self.video_path = path
        self.status_label.setText(f"Loaded: {os.path.basename(path)}")
        self.capture = cv2.VideoCapture(self.video_path)

        fps = self.capture.get(cv2.CAP_PROP_FPS)
        if fps > 0:
            frame_5 = int(fps * 5)
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_5)
        ok, frame = self.capture.read()
        if ok:
            self._show_frame(frame)
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def start_setting(self, line_num):
        if self.capture is None:
            QtWidgets.QMessageBox.warning(self, "No video", "Upload video first")
            return
        self.setting_line = line_num
        self.temp_points = []
        self.status_label.setText(f"Setting Line {line_num}: Click two points on the video preview")

    def reset_lines(self):
        self.line1 = None
        self.line2 = None
        self.coord_table.clearContents()
        self.status_label.setText("Lines reset")
        if self.capture:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if ok:
                self._show_frame(frame)
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def on_save_toggle(self, state):
        self.save_output = (state == QtCore.Qt.Checked)
        self.save_picker.setEnabled(self.save_output)

    def choose_save_path(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save annotated video", "", "MP4 files (*.mp4);;All files (*)"
        )
        if path:
            self.save_path = path
            self.status_label.setText(f"Save to: {os.path.basename(path)}")

    def reset_counts(self):
        self.counts = defaultdict(int)
        self.person_state = defaultdict(dict)
        self.entry_card.update_value(0)
        self.exit_card.update_value(0)
        self.status_label.setText("Counts reset")

    def on_preview_click(self, event):
        if not self.setting_line:
            return
        pm = self.video_label.pixmap()
        if pm is None:
            return

        # Get click position
        click_x = event.pos().x()
        click_y = event.pos().y()

        # Get label and pixmap dimensions
        label_w = self.video_label.width()
        label_h = self.video_label.height()
        pix_w = pm.width()
        pix_h = pm.height()

        # Calculate offset (pixmap is centered in label)
        x_offset = (label_w - pix_w) // 2
        y_offset = (label_h - pix_h) // 2

        # Check if click is within pixmap bounds
        if not (x_offset <= click_x <= x_offset + pix_w and y_offset <= click_y <= y_offset + pix_h):
            return

        # Map to pixmap coordinates
        pix_x = click_x - x_offset
        pix_y = click_y - y_offset

        # Get original video dimensions
        cap_w = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap_h = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Map to original video coordinates
        orig_x = int(pix_x / pix_w * cap_w)
        orig_y = int(pix_y / pix_h * cap_h)

        self.temp_points.append((orig_x, orig_y))
        self.status_label.setText(f"Point {len(self.temp_points)} set: ({orig_x}, {orig_y})")

        if len(self.temp_points) == 2:
            if self.setting_line == 1:
                self.line1 = tuple(self.temp_points)
                self.coord_table.setItem(0, 0, QtWidgets.QTableWidgetItem(str(self.line1[0][0])))
                self.coord_table.setItem(0, 1, QtWidgets.QTableWidgetItem(str(self.line1[0][1])))
                self.coord_table.setItem(1, 0, QtWidgets.QTableWidgetItem(str(self.line1[1][0])))
                self.coord_table.setItem(1, 1, QtWidgets.QTableWidgetItem(str(self.line1[1][1])))
            else:
                self.line2 = tuple(self.temp_points)
                self.coord_table.setItem(2, 0, QtWidgets.QTableWidgetItem(str(self.line2[0][0])))
                self.coord_table.setItem(2, 1, QtWidgets.QTableWidgetItem(str(self.line2[0][1])))
                self.coord_table.setItem(3, 0, QtWidgets.QTableWidgetItem(str(self.line2[1][0])))
                self.coord_table.setItem(3, 1, QtWidgets.QTableWidgetItem(str(self.line2[1][1])))

            self.setting_line = None
            self.temp_points = []
            self.status_label.setText(f"Line {1 if self.setting_line != 2 else 2} set successfully!")

            # Show updated frame with line
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if ok:
                self._show_frame(frame)
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def _show_frame(self, frame):
        vis = frame.copy()
        if self.line1:
            cv2.line(vis, self.line1[0], self.line1[1], (255, 0, 0), 3)
            cv2.putText(vis, "LINE 1", (self.line1[0][0] + 5, self.line1[0][1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        if self.line2:
            cv2.line(vis, self.line2[0], self.line2[1], (0, 0, 255), 3)
            cv2.putText(vis, "LINE 2", (self.line2[0][0] + 5, self.line2[0][1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        self.display_frame(vis)

    def on_submit(self):
        if self.video_path is None:
            QtWidgets.QMessageBox.warning(self, "Error", "Please upload a video first")
            return
        if self.line1 is None or self.line2 is None:
            QtWidgets.QMessageBox.warning(self, "Error", "Please set both lines first")
            return

        try:
            self.status_label.setText("Loading model...")
            QtWidgets.QApplication.processEvents()
            self.model = YOLO(self.model_input.text())
            self.status_label.setText("Model loaded successfully!")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Model load error", str(e))
            self.status_label.setText(f"Error: {str(e)}")
            return

        self.counts = defaultdict(int)
        self.person_state = defaultdict(dict)
        self.writer = None

        if self.save_output and self.save_path:
            cap_probe = cv2.VideoCapture(self.video_path)
            ok, sample = cap_probe.read()
            if not ok:
                QtWidgets.QMessageBox.critical(self, "Video error", "Cannot read video for writing.")
                cap_probe.release()
                return
            H, W = sample.shape[:2]
            fps = cap_probe.get(cv2.CAP_PROP_FPS)
            fps = fps if fps > 0 else 30
            self.writer = cv2.VideoWriter(self.save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            cap_probe.release()

        self.stop_flag = False
        self.thread = threading.Thread(target=self._processing_thread, daemon=True)
        self.thread.start()
        self.status_label.setText("Status: Processing video...")

    def on_cancel(self):
        self.stop_flag = True
        self.status_label.setText("Status: Stopping...")

    def _processing_thread(self):
        try:
            for result in self.model.track(
                    source=self.video_path,
                    tracker="bytetrack.yaml",
                    stream=True,
                    conf=0.35,
                    iou=0.5,
                    persist=True,
                    verbose=False
            ):
                if self.stop_flag:
                    break

                frame = result.orig_img.copy()

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    ids = result.boxes.id
                    clss = result.boxes.cls.cpu().numpy()
                    ids = ids.cpu().numpy().astype(int) if ids is not None else np.array([-1] * len(boxes))

                    person_class = None
                    if hasattr(self.model, "names") and self.model.names:
                        for k, v in self.model.names.items():
                            if str(v).lower() == "person":
                                person_class = int(k)
                                break

                    for xyxy, tid, conf, cls_idx in zip(boxes, ids, confs, clss):
                        if person_class is not None and cls_idx != person_class:
                            continue

                        c = center_of_bbox(xyxy)
                        s1 = side_of_line(c, self.line1[0], self.line1[1])
                        s2 = side_of_line(c, self.line2[0], self.line2[1])

                        state = self.person_state.get(tid, {
                            "prev_s1": s1,
                            "prev_s2": s2,
                            "entry_flag": False,
                            "exit_flag": False
                        })

                        # ENTRY: cross line1 then line2
                        if np.sign(s1) != np.sign(state["prev_s1"]):
                            state["entry_flag"] = True
                        if np.sign(s2) != np.sign(state["prev_s2"]) and state["entry_flag"]:
                            self.counts["entry"] += 1
                            state["entry_flag"] = False

                        # EXIT: cross line2 then line1
                        if np.sign(s2) != np.sign(state["prev_s2"]):
                            state["exit_flag"] = True
                        if np.sign(s1) != np.sign(state["prev_s1"]) and state["exit_flag"]:
                            self.counts["exit"] += 1
                            state["exit_flag"] = False

                        state["prev_s1"] = s1
                        state["prev_s2"] = s2
                        self.person_state[tid] = state

                        # Draw bounding box
                        x1, y1, x2, y2 = map(int, xyxy)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"ID:{tid} {conf:.2f}", (x1, max(0, y1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # Draw lines on frame
                    if self.line1:
                        cv2.line(frame, self.line1[0], self.line1[1], (255, 0, 0), 3)
                        cv2.putText(frame, "LINE 1", (self.line1[0][0] + 5, self.line1[0][1] - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    if self.line2:
                        cv2.line(frame, self.line2[0], self.line2[1], (0, 0, 255), 3)
                        cv2.putText(frame, "LINE 2", (self.line2[0][0] + 5, self.line2[0][1] - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # Draw counter overlay on video feed
                overlay_h = 80
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (frame.shape[1], overlay_h), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

                # Entry counter (Green)
                cv2.putText(frame, f"ENTRY: {self.counts['entry']}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

                # Exit counter (Red)
                entry_text_width = 250  # Approximate width for ENTRY text
                cv2.putText(frame, f"EXIT: {self.counts['exit']}", (entry_text_width, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

                # Update GUI counts
                self.update_entry_signal.emit(self.counts["entry"])
                self.update_exit_signal.emit(self.counts["exit"])

                # Display frame in GUI
                self.update_frame_signal.emit(frame)

                # Save if enabled
                if self.writer:
                    self.writer.write(frame)

        except Exception as e:
            self.update_status_signal.emit(f"Error: {str(e)}")
        finally:
            if self.writer:
                self.writer.release()
            if self.capture:
                self.capture.release()
            self.update_status_signal.emit("Status: Processing complete!")


def main():
    app = QtWidgets.QApplication(sys.argv)

    # Set application-wide font
    font = QtGui.QFont("Segoe UI", 10)
    app.setFont(font)

    window = PeopleFlowApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()