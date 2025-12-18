#!/usr/bin/env python3
"""
PeopleFlow GUI (single counting line) — updated with manual orientation and ENTRY/EXIT side selection,
and bounding box confidence display.

How to run:
  1) pip install ultralytics opencv-python PyQt5 numpy
  2) python PeopleFlow_GUI_singleline_updated.py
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

# ----------------------- Geometry / Helpers -----------------------
def side_of_line(p, a, b):
    """Signed side for point p relative to directed line a->b (cross product sign)."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

def center_of_bbox(xyxy):
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

# ----------------------- GUI App -----------------------
class PeopleFlowApp(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PeopleFlow — Single Line Counting (ENTRY/EXIT)")
        self.resize(1000, 700)

        # default model path
        self.default_model = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\runs\train\people-counter32\weights\best.pt"

        # state
        self.model = None
        self.video_path = None
        self.capture = None
        self.thread = None
        self.stop_flag = False

        # counting state
        self.counts = defaultdict(int)
        self.prev_side = {}

        # single line
        self.line = None

        # save options
        self.save_output = False
        self.save_path = None

        # UI build
        self._build_ui()

    def _build_ui(self):
        layout = QtWidgets.QHBoxLayout(self)

        # Left controls
        left = QtWidgets.QVBoxLayout()

        # model input
        model_h = QtWidgets.QHBoxLayout()
        self.model_input = QtWidgets.QLineEdit(self.default_model)
        model_h.addWidget(QtWidgets.QLabel("Model (.pt):"))
        model_h.addWidget(self.model_input)
        left.addLayout(model_h)

        # upload
        self.upload_btn = QtWidgets.QPushButton("Upload Video")
        self.upload_btn.clicked.connect(self.on_upload)
        left.addWidget(self.upload_btn)

        # set line button
        self.set_line_btn = QtWidgets.QPushButton("Set Line")
        self.set_line_btn.clicked.connect(self.start_setting)
        left.addWidget(self.set_line_btn)

        # reset coords
        self.reset_btn = QtWidgets.QPushButton("Reset Line")
        self.reset_btn.clicked.connect(self.reset_line)
        left.addWidget(self.reset_btn)

        # save output checkbox + picker
        self.save_chk = QtWidgets.QCheckBox("Save annotated output")
        self.save_chk.stateChanged.connect(self.on_save_toggle)
        left.addWidget(self.save_chk)
        self.save_picker = QtWidgets.QPushButton("Choose save file")
        self.save_picker.clicked.connect(self.choose_save_path)
        self.save_picker.setEnabled(False)
        left.addWidget(self.save_picker)

        # reset counts button
        self.reset_counts_btn = QtWidgets.QPushButton("Reset Counts")
        self.reset_counts_btn.clicked.connect(self.reset_counts)
        left.addWidget(self.reset_counts_btn)

        # table for line coords
        self.coord_table = QtWidgets.QTableWidget(2, 2)
        self.coord_table.setHorizontalHeaderLabels(["X", "Y"])
        self.coord_table.setVerticalHeaderLabels(["Line P1", "Line P2"])
        left.addWidget(QtWidgets.QLabel("Line coordinates (set via preview):"))
        left.addWidget(self.coord_table)

        # ---------------- Orientation & ENTRY/EXIT selection ----------------
        left.addWidget(QtWidgets.QLabel("Line Orientation:"))
        self.orientation_combo = QtWidgets.QComboBox()
        self.orientation_combo.addItems(["Vertical", "Horizontal"])
        self.orientation_combo.currentTextChanged.connect(self.update_side_options)
        left.addWidget(self.orientation_combo)

        left.addWidget(QtWidgets.QLabel("Which side is ENTRY?"))
        self.side_combo = QtWidgets.QComboBox()
        self.side_combo.addItems(["Left", "Right"])  # default for Vertical
        left.addWidget(self.side_combo)

        # submit/cancel
        h = QtWidgets.QHBoxLayout()
        self.submit_btn = QtWidgets.QPushButton("Submit (Run)")
        self.submit_btn.clicked.connect(self.on_submit)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.on_cancel)
        h.addWidget(self.submit_btn)
        h.addWidget(self.cancel_btn)
        left.addLayout(h)

        # status & counts display (GUI)
        self.status_label = QtWidgets.QLabel("Status: Idle")
        left.addWidget(self.status_label)
        self.gui_counts_label = QtWidgets.QLabel("ENTRY: 0    EXIT: 0")
        left.addWidget(self.gui_counts_label)

        left.addStretch()
        layout.addLayout(left, 0)

        # Right: preview
        right = QtWidgets.QVBoxLayout()
        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(800, 600)
        self.video_label.setStyleSheet("background: #222; border: 1px solid #444;")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        right.addWidget(self.video_label)
        self.video_label.mousePressEvent = self.on_preview_click
        layout.addLayout(right, 1)

    # ---------------- GUI Handlers ----------------
    def update_side_options(self, text):
        self.side_combo.clear()
        if text == "Vertical":
            self.side_combo.addItems(["Left", "Right"])
        else:
            self.side_combo.addItems(["Top", "Bottom"])

    def on_upload(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select video file", "", "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        if not path:
            return
        self.video_path = path
        self.status_label.setText(f"Loaded: {os.path.basename(path)}")
        self.capture = cv2.VideoCapture(self.video_path)

        # Jump to 5 seconds
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        frame_5sec = int(fps * 5)
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_5sec)
        ok, frame = self.capture.read()
        if ok:
            self._show_frame(frame)
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset for processing

    def start_setting(self):
        if self.capture is None:
            QtWidgets.QMessageBox.warning(self, "No video", "Please upload a video first.")
            return
        self.setting_line = True
        self.temp_points = []
        self.status_label.setText("Setting line: click two points on preview")

    def reset_line(self):
        self.line = None
        self.coord_table.clearContents()
        self.status_label.setText("Line reset")

    def on_save_toggle(self, state):
        self.save_output = (state == QtCore.Qt.Checked)
        self.save_picker.setEnabled(self.save_output)

    def choose_save_path(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save annotated video", "", "MP4 files (*.mp4);;All files (*)")
        if not path:
            return
        self.save_path = path
        self.status_label.setText(f"Save to: {os.path.basename(path)}")

    def reset_counts(self):
        self.counts = defaultdict(int)
        self.prev_side = {}
        self.gui_counts_label.setText("ENTRY: 0    EXIT: 0")
        self.status_label.setText("Counts reset")

    def on_preview_click(self, event):
        if not hasattr(self, 'setting_line') or not self.setting_line:
            return
        pm = self.video_label.pixmap()
        if pm is None:
            return
        label_rect = self.video_label.contentsRect()
        scaled = pm.size()
        x = event.pos().x()
        y = event.pos().y()
        w_label, h_label = label_rect.width(), label_rect.height()
        w_pix, h_pix = scaled.width(), scaled.height()
        x0 = (w_label - w_pix) // 2
        y0 = (h_label - h_pix) // 2
        if not (x0 <= x <= x0 + w_pix and y0 <= y <= y0 + h_pix):
            return
        rel_x = x - x0
        rel_y = y - y0
        cap_w = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap_h = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        mapped_x = int(rel_x / w_pix * cap_w)
        mapped_y = int(rel_y / h_pix * cap_h)

        if not hasattr(self, 'temp_points'):
            self.temp_points = []
        self.temp_points.append((mapped_x, mapped_y))
        self.status_label.setText(f"Point set: {mapped_x}, {mapped_y}")

        if len(self.temp_points) == 2:
            self.line = (self.temp_points[0], self.temp_points[1])
            self.coord_table.setItem(0, 0, QtWidgets.QTableWidgetItem(str(self.line[0][0])))
            self.coord_table.setItem(0, 1, QtWidgets.QTableWidgetItem(str(self.line[0][1])))
            self.coord_table.setItem(1, 0, QtWidgets.QTableWidgetItem(str(self.line[1][0])))
            self.coord_table.setItem(1, 1, QtWidgets.QTableWidgetItem(str(self.line[1][1])))
            self.setting_line = False
            self.temp_points = []
            self.status_label.setText("Line set.")
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if ok:
                self._show_frame(frame)

    def _show_frame(self, frame):
        vis = frame.copy()
        if self.line is not None:
            cv2.line(vis, self.line[0], self.line[1], (255, 0, 0), 2)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(self.video_label.width(), self.video_label.height(),
                                                   QtCore.Qt.KeepAspectRatio)
        self.video_label.setPixmap(pix)

    # ------------------- Run / Cancel -------------------
    def on_submit(self):
        if self.video_path is None:
            QtWidgets.QMessageBox.warning(self, "No video", "Please upload a video before running.")
            return
        if self.line is None:
            QtWidgets.QMessageBox.warning(self, "No line", "Please set the counting line before running.")
            return

        # load model
        model_path = self.model_input.text().strip()
        try:
            self.status_label.setText("Loading model...")
            QtWidgets.QApplication.processEvents()
            self.model = YOLO(model_path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Model load error", str(e))
            return

        self.counts = defaultdict(int)
        self.prev_side = {}

        # Prepare writer if save requested
        self.writer = None
        if self.save_output and self.save_path:
            cap_probe = cv2.VideoCapture(self.video_path)
            ok, sample = cap_probe.read()
            if not ok:
                QtWidgets.QMessageBox.critical(self, "Video error", "Cannot read video for writing.")
                cap_probe.release()
                return
            H, W = sample.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(self.save_path, fourcc, 30.0, (W, H))
            cap_probe.release()

        self.stop_flag = False
        self.thread = threading.Thread(target=self._processing_thread, daemon=True)
        self.thread.start()
        self.status_label.setText("Running...")

    def on_cancel(self):
        self.stop_flag = True
        self.status_label.setText("Stopping...")

    # ------------------- Processing Thread -------------------
    def _processing_thread(self):
        try:
            tracker_cfg = "bytetrack.yaml"
            fps_avg = None
            t_last = time.time()
            for result in self.model.track(
                source=self.video_path,
                tracker=tracker_cfg,
                stream=True,
                conf=0.35,
                iou=0.5,
                device=None,
                classes=None,
                persist=True,
                verbose=False,
            ):
                if self.stop_flag:
                    break

                frame = result.orig_img.copy()
                t_now = time.time()
                fps = 1.0 / max(1e-6, (t_now - t_last))
                fps_avg = fps if fps_avg is None else (0.9 * fps_avg + 0.1 * fps)
                t_last = t_now

                counted_this_frame = set()
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    ids = result.boxes.id
                    clss = result.boxes.cls
                    ids = ids.cpu().numpy().astype(int) if ids is not None else np.array([-1] * len(boxes))
                    clss = clss.cpu().numpy().astype(int) if clss is not None else np.array([0] * len(boxes))

                    person_class = None
                    if hasattr(self.model, "names") and self.model.names is not None:
                        for k, v in self.model.names.items():
                            if str(v).lower() == "person":
                                person_class = int(k)
                                break

                    id_to_box = {}
                    id_to_conf = {}

                    for xyxy, tid, cls_idx, conf in zip(boxes, ids, clss, confs):
                        if person_class is not None and cls_idx != person_class:
                            continue
                        c = center_of_bbox(xyxy)
                        s = side_of_line(c, self.line[0], self.line[1])

                        # Determine ENTRY/EXIT using orientation and side choice
                        orientation = self.orientation_combo.currentText()
                        side_in = self.side_combo.currentText()

                        if tid != -1:
                            if tid in self.prev_side:
                                prev = self.prev_side[tid]
                                if prev <= 0 < s or s <= 0 < prev:
                                    nx, ny = (self.line[1][1] - self.line[0][1], -(self.line[1][0] - self.line[0][0]))
                                    vx, vy = (c[0] - (self.line[0][0] + self.line[1][0]) / 2.0,
                                              c[1] - (self.line[0][1] + self.line[1][1]) / 2.0)
                                    dir_score = nx * vx + ny * vy

                                    # Map according to manual selection
                                    if orientation == "Vertical":
                                        if side_in == "Left":
                                            if dir_score > 0: self.counts["entry"] += 1
                                            else: self.counts["exit"] += 1
                                        else:  # Right
                                            if dir_score > 0: self.counts["exit"] += 1
                                            else: self.counts["entry"] += 1
                                    else:  # Horizontal
                                        if side_in == "Top":
                                            if dir_score > 0: self.counts["entry"] += 1
                                            else: self.counts["exit"] += 1
                                        else:  # Bottom
                                            if dir_score > 0: self.counts["exit"] += 1
                                            else: self.counts["entry"] += 1

                                    counted_this_frame.add(tid)
                            self.prev_side[tid] = s

                        id_to_box[int(tid)] = xyxy
                        id_to_conf[int(tid)] = conf

                    for tid, xyxy in id_to_box.items():
                        x1, y1, x2, y2 = map(int, xyxy)
                        color = (0, 255, 0) if tid in counted_this_frame else (0, 165, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        conf_val = id_to_conf.get(tid, 0)
                        cv2.putText(frame, f"Person {conf_val:.2f}", (x1, max(0, y1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                cv2.line(frame, self.line[0], self.line[1], (0, 255, 255), 2)
                cv2.circle(frame, self.line[0], 5, (0, 255, 255), -1)
                cv2.circle(frame, self.line[1], 5, (0, 255, 255), -1)

                cv2.putText(frame, f"ENTRY: {self.counts['entry']}  EXIT: {self.counts['exit']}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame, f"{fps_avg:.1f} FPS", (frame.shape[1] - 140, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                QtCore.QMetaObject.invokeMethod(self.gui_counts_label, "setText", QtCore.Qt.QueuedConnection,
                                                QtCore.Q_ARG(str, f"ENTRY: {self.counts['entry']}    EXIT: {self.counts['exit']}"))

                if self.writer is not None:
                    self.writer.write(frame)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                bytes_per_line = ch * w
                qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
                pix = QtGui.QPixmap.fromImage(qimg).scaled(self.video_label.width(), self.video_label.height(),
                                                           QtCore.Qt.KeepAspectRatio)
                QtCore.QMetaObject.invokeMethod(self.video_label, "setPixmap", QtCore.Qt.QueuedConnection,
                                                QtCore.Q_ARG(QtGui.QPixmap, pix))

        finally:
            if hasattr(self, 'writer') and self.writer is not None:
                self.writer.release()
            self.status_label.setText("Done")
            self.stop_flag = False

# ----------------------- main -----------------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    w = PeopleFlowApp()
    w.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()