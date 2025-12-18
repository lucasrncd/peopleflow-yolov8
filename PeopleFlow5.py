#!/usr/bin/env python3
"""
PeopleFlow GUI — Dual line counting for ENTRY/EXIT with fast processing and colored lines
How to run:
  1) pip install ultralytics opencv-python PyQt5 numpy
  2) python PeopleFlow4.py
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


def sign_nonzero(v, eps=1e-3):
    """
    Treat values with absolute value < eps as 'on the line' (sign 0).
    Returns: 0 if near zero, else int(np.sign(v))
    """
    return 0 if abs(v) < eps else int(np.sign(v))


# ---------------- GUI App ----------------
class PeopleFlowApp(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PeopleFlow")
        self.resize(1100, 700)

        # Default model path
        self.default_model = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\runs\train\people-counter32\weights\best.pt"

        # State
        self.model = None
        self.video_path = None
        self.capture = None
        self.thread = None
        self.stop_flag = False

        # Counting
        self.counts = defaultdict(int)
        # person_state will hold per-tracker ID state:
        # { tid: {"prev_s1": float, "prev_s2": float, "entry_flag": bool, "exit_flag": bool} }
        self.person_state = defaultdict(dict)

        # Lines
        self.line1 = None
        self.line2 = None
        self.setting_line = None
        self.temp_points = []

        # Save options
        self.save_output = False
        self.save_path = None

        self._build_ui()

    def _build_ui(self):
        layout = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()

        # Title
        title = QtWidgets.QLabel("PeopleFlow")
        title.setAlignment(QtCore.Qt.AlignCenter)
        font = title.font()
        font.setPointSize(20)
        font.setBold(True)
        title.setFont(font)
        left.addWidget(title)

        # Model input
        model_h = QtWidgets.QHBoxLayout()
        self.model_input = QtWidgets.QLineEdit(self.default_model)
        model_h.addWidget(QtWidgets.QLabel("Model (.pt):"))
        model_h.addWidget(self.model_input)
        left.addLayout(model_h)

        # Upload
        self.upload_btn = QtWidgets.QPushButton("Upload Video")
        self.upload_btn.clicked.connect(self.on_upload)
        left.addWidget(self.upload_btn)

        # Line buttons
        self.set_line1_btn = QtWidgets.QPushButton("Set Line 1")
        self.set_line1_btn.clicked.connect(lambda: self.start_setting(1))
        left.addWidget(self.set_line1_btn)

        self.set_line2_btn = QtWidgets.QPushButton("Set Line 2")
        self.set_line2_btn.clicked.connect(lambda: self.start_setting(2))
        left.addWidget(self.set_line2_btn)

        # Reset lines
        self.reset_btn = QtWidgets.QPushButton("Reset Lines")
        self.reset_btn.clicked.connect(self.reset_lines)
        left.addWidget(self.reset_btn)

        # Save output
        self.save_chk = QtWidgets.QCheckBox("Save annotated output")
        self.save_chk.stateChanged.connect(self.on_save_toggle)
        left.addWidget(self.save_chk)
        self.save_picker = QtWidgets.QPushButton("Choose save file")
        self.save_picker.clicked.connect(self.choose_save_path)
        self.save_picker.setEnabled(False)
        left.addWidget(self.save_picker)

        # Reset counts
        self.reset_counts_btn = QtWidgets.QPushButton("Reset Counts")
        self.reset_counts_btn.clicked.connect(self.reset_counts)
        left.addWidget(self.reset_counts_btn)

        # Line coordinate table
        self.coord_table = QtWidgets.QTableWidget(4, 2)
        self.coord_table.setHorizontalHeaderLabels(["X", "Y"])
        self.coord_table.setVerticalHeaderLabels(["Line1 P1", "Line1 P2", "Line2 P1", "Line2 P2"])
        left.addWidget(QtWidgets.QLabel("Line coordinates:"))
        left.addWidget(self.coord_table)

        # Submit / Cancel
        h = QtWidgets.QHBoxLayout()
        self.submit_btn = QtWidgets.QPushButton("Submit (Run)")
        self.submit_btn.clicked.connect(self.on_submit)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.on_cancel)
        h.addWidget(self.submit_btn)
        h.addWidget(self.cancel_btn)
        left.addLayout(h)

        # Status
        self.status_label = QtWidgets.QLabel("Status: Idle")
        left.addWidget(self.status_label)

        # Counts - larger font
        self.gui_counts_label = QtWidgets.QLabel("ENTRY: 0    EXIT: 0")
        self.gui_counts_label.setAlignment(QtCore.Qt.AlignCenter)
        count_font = self.gui_counts_label.font()
        count_font.setPointSize(16)
        count_font.setBold(True)
        self.gui_counts_label.setFont(count_font)
        left.addWidget(self.gui_counts_label)

        left.addStretch()
        layout.addLayout(left, 0)

        # Video preview
        right = QtWidgets.QVBoxLayout()
        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(800, 600)
        self.video_label.setStyleSheet("background: #222; border: 1px solid #444;")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        self.video_label.mousePressEvent = self.on_preview_click
        right.addWidget(self.video_label)
        layout.addLayout(right, 1)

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
        self.status_label.setText(f"Setting Line {line_num}: click two points on preview")

    def reset_lines(self):
        self.line1 = None
        self.line2 = None
        self.coord_table.clearContents()
        self.status_label.setText("Lines reset")
        ok, frame = self.capture.read()
        if ok:
            self._show_frame(frame)

    def on_save_toggle(self, state):
        self.save_output = (state == QtCore.Qt.Checked)
        self.save_picker.setEnabled(self.save_output)

    def choose_save_path(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save annotated video", "",
                                                        "MP4 files (*.mp4);;All files (*)")
        if path:
            self.save_path = path
            self.status_label.setText(f"Save to: {os.path.basename(path)}")

    def reset_counts(self):
        self.counts = defaultdict(int)
        self.person_state = defaultdict(dict)
        self.gui_counts_label.setText("ENTRY: 0    EXIT: 0")
        self.status_label.setText("Counts reset")

    def on_preview_click(self, event):
        if not self.setting_line:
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

        self.temp_points.append((mapped_x, mapped_y))
        self.status_label.setText(f"Point set: {mapped_x},{mapped_y}")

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
            self.status_label.setText("Line set.")
            ok, frame = self.capture.read()
            if ok:
                self._show_frame(frame)

    def _show_frame(self, frame):
        vis = frame.copy()
        if self.line1:
            cv2.line(vis, self.line1[0], self.line1[1], (255, 0, 0), 2)
            cv2.putText(vis, "L1", (self.line1[0][0] + 5, self.line1[0][1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        if self.line2:
            cv2.line(vis, self.line2[0], self.line2[1], (0, 0, 255), 2)
            cv2.putText(vis, "L2", (self.line2[0][0] + 5, self.line2[0][1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(self.video_label.width(), self.video_label.height(),
                                                   QtCore.Qt.KeepAspectRatio)
        self.video_label.setPixmap(pix)

    def on_submit(self):
        if self.video_path is None or self.line1 is None or self.line2 is None:
            QtWidgets.QMessageBox.warning(self, "Error", "Upload video and set both lines first")
            return
        try:
            self.status_label.setText("Loading model...")
            QtWidgets.QApplication.processEvents()
            self.model = YOLO(self.model_input.text())
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Model load error", str(e))
            return

        self.counts = defaultdict(int)
        self.person_state = defaultdict(dict)
        self.writer = None
        if self.save_output and self.save_path:
            cap_probe = cv2.VideoCapture(self.video_path)
            ok, sample = cap_probe.read()
            if not ok:
                QtWidgets.QMessageBox.critical(self, "Video error", "Cannot read video for writing.")
                return
            H, W = sample.shape[:2]
            self.writer = cv2.VideoWriter(self.save_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
            cap_probe.release()

        self.stop_flag = False
        self.thread = threading.Thread(target=self._processing_thread, daemon=True)
        self.thread.start()
        self.status_label.setText("Running...")

    def on_cancel(self):
        self.stop_flag = True
        self.status_label.setText("Stopping...")

    def _processing_thread(self):
        try:
            t_last = time.time()
            for result in self.model.track(source=self.video_path, tracker="bytetrack.yaml", stream=True, conf=0.35,
                                           iou=0.5, persist=True, verbose=False):
                if self.stop_flag: break
                frame = result.orig_img.copy()
                t_now = time.time()
                t_last = t_now

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confs = result.boxes.conf.cpu().numpy()
                    ids = result.boxes.id
                    clss = result.boxes.cls
                    ids = ids.cpu().numpy().astype(int) if ids is not None else np.array([-1] * len(boxes))

                    person_class = None
                    if hasattr(self.model, "names") and self.model.names:
                        for k, v in self.model.names.items():
                            if str(v).lower() == "person": person_class = int(k); break

                    for xyxy, tid, conf, cls_idx in zip(boxes, ids, confs, clss):
                        if person_class is not None and cls_idx != person_class:
                            # not a person class
                            continue

                        # compute center and signed distances to both lines
                        c = center_of_bbox(xyxy)
                        s1 = side_of_line(c, self.line1[0], self.line1[1])
                        s2 = side_of_line(c, self.line2[0], self.line2[1])

                        # --- NEW: handle untracked detections (tid == -1) by not updating counts ---
                        x1, y1, x2, y2 = map(int, xyxy)
                        # draw bbox and conf for visibility
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"{conf:.2f}", (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (255, 255, 255), 1)

                        if tid == -1:
                            # can't reliably track this object — skip counting/state update
                            continue

                        # If we haven't seen this ID before, initialize state and SKIP crossing checks this frame
                        if tid not in self.person_state or not self.person_state[tid]:
                            self.person_state[tid] = {
                                "prev_s1": s1,
                                "prev_s2": s2,
                                "entry_flag": False,
                                "exit_flag": False
                            }
                            # skip detection on first-seen frame to avoid false positives
                            continue

                        # existing state
                        state = self.person_state[tid]

                        # safe sign values (treat near-zero as 0)
                        prev_s1_sign = sign_nonzero(state["prev_s1"])
                        prev_s2_sign = sign_nonzero(state["prev_s2"])
                        s1_sign = sign_nonzero(s1)
                        s2_sign = sign_nonzero(s2)

                        # Entry logic: pass line1 then line2
                        if prev_s1_sign != 0 and s1_sign != prev_s1_sign:
                            state["entry_flag"] = True
                        if prev_s2_sign != 0 and s2_sign != prev_s2_sign and state.get("entry_flag", False):
                            self.counts["entry"] += 1
                            state["entry_flag"] = False

                        # Exit logic: pass line2 then line1
                        if prev_s2_sign != 0 and s2_sign != prev_s2_sign:
                            state["exit_flag"] = True
                        if prev_s1_sign != 0 and s1_sign != prev_s1_sign and state.get("exit_flag", False):
                            self.counts["exit"] += 1
                            state["exit_flag"] = False

                        # update stored raw signed distances (not the sign) for next frame
                        state["prev_s1"] = s1
                        state["prev_s2"] = s2
                        self.person_state[tid] = state

                if self.line1:
                    cv2.line(frame, self.line1[0], self.line1[1], (255, 0, 0), 2)
                    cv2.putText(frame, "L1", (self.line1[0][0] + 5, self.line1[0][1] - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                if self.line2:
                    cv2.line(frame, self.line2[0], self.line2[1], (0, 0, 255), 2)
                    cv2.putText(frame, "L2", (self.line2[0][0] + 5, self.line2[0][1] - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                cv2.putText(frame, f"ENTRY: {self.counts['entry']}  EXIT: {self.counts['exit']}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                QtCore.QMetaObject.invokeMethod(self.gui_counts_label, "setText", QtCore.Qt.QueuedConnection,
                                                QtCore.Q_ARG(str,
                                                             f"ENTRY: {self.counts['entry']}    EXIT: {self.counts['exit']}"))

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
                pix = QtGui.QPixmap.fromImage(qimg).scaled(self.video_label.width(), self.video_label.height(),
                                                           QtCore.Qt.KeepAspectRatio)
                QtCore.QMetaObject.invokeMethod(self.video_label, "setPixmap", QtCore.Qt.QueuedConnection,
                                                QtCore.Q_ARG(QtGui.QPixmap, pix))

                if self.writer: self.writer.write(frame)

        finally:
            if hasattr(self, "writer") and self.writer: self.writer.release()
            self.status_label.setText("Done")
            self.stop_flag = False


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = PeopleFlowApp()
    w.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
