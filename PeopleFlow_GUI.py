#!/usr/bin/env python3
"""
PeopleFlow GUI — Upload video, set two vertical lines, and run YOLOv8 counting.

How to run (no long terminal args):
  1) Install requirements: pip install ultralytics opencv-python PyQt5 numpy
  2) Double-click this file or run: python PeopleFlow_GUI.py

Features:
 - Upload video file
 - Click Set Line 1 / Set Line 2 then click twice on preview to set each line's endpoints
 - Submit to run detection + lightweight centroid tracking + counting
 - ENTRY/EXIT/TOTAL display at bottom-left (TOTAL = ENTRY - EXIT)
 - Bounding boxes: GREEN for the box that *just got counted* on that frame, ORANGE otherwise
 - Labels: "<id> Person <conf>" shown near each box

Notes:
 - This script uses a simple Centroid Tracker (fast, simple). If you prefer SORT/ByteTrack later, we can swap.
 - Default model path is prefilled with your provided path. Change it in the GUI if needed.
"""

import sys
import time
import threading
from collections import OrderedDict
import math

import cv2
import numpy as np
from ultralytics import YOLO
from PyQt5 import QtCore, QtGui, QtWidgets


# -------------------------- Simple Centroid Tracker --------------------------
class CentroidTracker:
    def __init__(self, max_distance=80, max_disappeared=50):
        self.next_object_id = 0
        self.objects = OrderedDict()  # id -> centroid_x
        self.disappeared = OrderedDict()  # id -> frames not seen
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared
        # keep extra state per id
        self.info = {}  # id -> {'last_x': float, 'counted': None|'entry'|'exit'}

    def register(self, centroid_x):
        oid = self.next_object_id
        self.next_object_id += 1
        self.objects[oid] = centroid_x
        self.disappeared[oid] = 0
        self.info[oid] = {'last_x': centroid_x, 'counted': None}
        return oid

    def deregister(self, oid):
        if oid in self.objects:
            del self.objects[oid]
        if oid in self.disappeared:
            del self.disappeared[oid]
        if oid in self.info:
            del self.info[oid]

    def update(self, input_centroids):
        """input_centroids: list of centroid_x floats for current frame"""
        if len(input_centroids) == 0:
            # mark all as disappeared
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return {}

        if len(self.objects) == 0:
            # register all
            new_ids = {}
            for c in input_centroids:
                oid = self.register(c)
                new_ids[oid] = c
            return new_ids

        # build distance matrix
        object_ids = list(self.objects.keys())
        object_centroids = [self.objects[oid] for oid in object_ids]

        D = np.zeros((len(object_centroids), len(input_centroids)), dtype="float")
        for i, oc in enumerate(object_centroids):
            for j, ic in enumerate(input_centroids):
                D[i, j] = abs(oc - ic)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        assigned_rows, assigned_cols = set(), set()
        updates = {}

        for r, c in zip(rows, cols):
            if r in assigned_rows or c in assigned_cols:
                continue
            if D[r, c] > self.max_distance:
                continue
            oid = object_ids[r]
            self.objects[oid] = input_centroids[c]
            self.disappeared[oid] = 0
            self.info[oid]['last_x'] = input_centroids[c]
            updates[oid] = input_centroids[c]
            assigned_rows.add(r)
            assigned_cols.add(c)

        # mark unmatched existing objects as disappeared
        unmatched_rows = set(range(0, D.shape[0])) - assigned_rows
        for r in unmatched_rows:
            oid = object_ids[r]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                self.deregister(oid)

        # register new centroids that were not assigned
        unmatched_cols = set(range(0, D.shape[1])) - assigned_cols
        for c in unmatched_cols:
            oid = self.register(input_centroids[c])
            updates[oid] = input_centroids[c]

        return updates


# -------------------------- GUI Application --------------------------
class PeopleFlowApp(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PeopleFlow — Upload, Set Lines, Run")
        self.resize(1000, 700)

        # Default model path (from user provided)
        self.default_model = r"C:\Users\Auralytical\Downloads\DA PROJECT\combined_yolov8\runs\train\people-counter2\weights\best.pt"

        self.model = None
        self.model_path = self.default_model
        self.video_path = None
        self.capture = None
        self.playing = False
        self.thread = None
        self.stop_flag = False

        # Counting state
        self.entry_count = 0
        self.exit_count = 0

        # Lines (each line: [(x1,y1),(x2,y2)] or None)
        self.line1 = None  # BLUE (left)
        self.line2 = None  # RED (right)

        # UI state for coordinate setting
        self.setting_line = None  # 'line1' or 'line2'
        self.temp_points = []

        # tracker
        self.tracker = CentroidTracker(max_distance=100, max_disappeared=40)

        # UI layout
        self._build_ui()

    def _build_ui(self):
        layout = QtWidgets.QHBoxLayout(self)

        # Left column: controls and table
        left = QtWidgets.QVBoxLayout()

        # Model path
        model_h = QtWidgets.QHBoxLayout()
        self.model_input = QtWidgets.QLineEdit(self.default_model)
        model_h.addWidget(QtWidgets.QLabel("Model (.pt):"))
        model_h.addWidget(self.model_input)
        left.addLayout(model_h)

        # Upload button
        self.upload_btn = QtWidgets.QPushButton("Upload Video")
        self.upload_btn.clicked.connect(self.on_upload)
        left.addWidget(self.upload_btn)

        # Set Line Buttons
        self.set_line1_btn = QtWidgets.QPushButton("Set Line 1 (BLUE)")
        self.set_line1_btn.clicked.connect(lambda: self.start_setting('line1'))
        self.set_line2_btn = QtWidgets.QPushButton("Set Line 2 (RED)")
        self.set_line2_btn.clicked.connect(lambda: self.start_setting('line2'))
        left.addWidget(self.set_line1_btn)
        left.addWidget(self.set_line2_btn)

        # Reset coords
        self.reset_btn = QtWidgets.QPushButton("Reset Coordinates")
        self.reset_btn.clicked.connect(self.reset_coordinates)
        left.addWidget(self.reset_btn)

        # Table: coordinates
        self.coord_table = QtWidgets.QTableWidget(2, 2)
        self.coord_table.setHorizontalHeaderLabels(["X", "Y"])
        self.coord_table.setVerticalHeaderLabels(["Line 1 P1", "Line 1 P2"])  # will change when both lines set
        left.addWidget(QtWidgets.QLabel("Coordinates (click Set Line → click preview twice):"))
        left.addWidget(self.coord_table)

        # Instructions
        inst = QtWidgets.QLabel(
            "Instructions:\n1) Upload video.\n2) Click Set Line 1 (BLUE) then click twice on preview.\n3) Click Set Line 2 (RED) then click twice.\n4) Press Submit to start counting.")
        inst.setWordWrap(True)
        left.addWidget(inst)

        # Submit / Cancel
        h = QtWidgets.QHBoxLayout()
        self.submit_btn = QtWidgets.QPushButton("Submit (Run)")
        self.submit_btn.clicked.connect(self.on_submit)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.on_cancel)
        h.addWidget(self.submit_btn)
        h.addWidget(self.cancel_btn)
        left.addLayout(h)

        # status label
        self.status_label = QtWidgets.QLabel("Status: Idle")
        left.addWidget(self.status_label)

        left.addStretch()
        layout.addLayout(left, 0)

        # Right column: video preview
        right = QtWidgets.QVBoxLayout()
        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(800, 600)
        self.video_label.setStyleSheet("background: #222; border: 1px solid #444;")
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        right.addWidget(self.video_label)

        # connect mouse
        self.video_label.mousePressEvent = self.on_preview_click

        layout.addLayout(right, 1)

        # bottom info overlay
        info_h = QtWidgets.QHBoxLayout()
        self.info_entry = QtWidgets.QLabel("ENTRY: 0")
        self.info_exit = QtWidgets.QLabel("EXIT: 0")
        self.info_total = QtWidgets.QLabel("TOTAL: 0")
        info_h.addWidget(self.info_entry)
        info_h.addWidget(self.info_exit)
        info_h.addWidget(self.info_total)
        right.addLayout(info_h)

    # ---------------------- UI Handlers ----------------------
    def on_upload(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select video file", "", "Video Files (*.mp4 *.avi *.mov *.mkv)")
        if not path:
            return
        self.video_path = path
        self.status_label.setText(f"Loaded: {path}")
        # open capture and show first frame
        self.capture = cv2.VideoCapture(self.video_path)
        ok, frame = self.capture.read()
        if ok:
            self.show_frame(frame)
            # reset capture position
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def start_setting(self, line_name):
        if self.capture is None:
            QtWidgets.QMessageBox.warning(self, "No video", "Please upload a video first.")
            return
        self.setting_line = line_name
        self.temp_points = []
        self.status_label.setText(f"Setting {line_name}. Click two points on preview.")

    def reset_coordinates(self):
        self.line1 = None
        self.line2 = None
        self.coord_table.clearContents()
        self.coord_table.setVerticalHeaderLabels(["Line 1 P1", "Line 1 P2"])
        self.status_label.setText("Coordinates reset")

    def on_preview_click(self, event):
        if self.setting_line is None or self.capture is None:
            return
        # map click to image coords
        label_w = self.video_label.width()
        label_h = self.video_label.height()
        pix = self.video_label.pixmap()
        if pix is None:
            return
        img_w = pix.width()
        img_h = pix.height()
        # determine scale and offsets
        scaled_w = img_w
        scaled_h = img_h
        x = event.pos().x()
        y = event.pos().y()
        # assume image scaled to label size
        # map directly by proportion
        cap_w = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap_h = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        mapped_x = int(x / label_w * cap_w)
        mapped_y = int(y / label_h * cap_h)

        self.temp_points.append((mapped_x, mapped_y))
        self.status_label.setText(f"Point set: {mapped_x}, {mapped_y}")

        if len(self.temp_points) == 2:
            if self.setting_line == 'line1':
                self.line1 = (self.temp_points[0], self.temp_points[1])
                # fill table
                self.coord_table.setVerticalHeaderLabels(["Line 1 P1", "Line 1 P2"])
                self.coord_table.setItem(0, 0, QtWidgets.QTableWidgetItem(str(self.line1[0][0])))
                self.coord_table.setItem(0, 1, QtWidgets.QTableWidgetItem(str(self.line1[0][1])))
                self.coord_table.setItem(1, 0, QtWidgets.QTableWidgetItem(str(self.line1[1][0])))
                self.coord_table.setItem(1, 1, QtWidgets.QTableWidgetItem(str(self.line1[1][1])))
            else:
                self.line2 = (self.temp_points[0], self.temp_points[1])
                # update table headers to show both lines
                self.coord_table.setRowCount(4)
                self.coord_table.setVerticalHeaderLabels(["Line1 P1", "Line1 P2", "Line2 P1", "Line2 P2"])
                self.coord_table.setItem(0, 0, QtWidgets.QTableWidgetItem(str(self.line1[0][0] if self.line1 else '')))
                self.coord_table.setItem(0, 1, QtWidgets.QTableWidgetItem(str(self.line1[0][1] if self.line1 else '')))
                self.coord_table.setItem(1, 0, QtWidgets.QTableWidgetItem(str(self.line1[1][0] if self.line1 else '')))
                self.coord_table.setItem(1, 1, QtWidgets.QTableWidgetItem(str(self.line1[1][1] if self.line1 else '')))
                self.coord_table.setItem(2, 0, QtWidgets.QTableWidgetItem(str(self.line2[0][0])))
                self.coord_table.setItem(2, 1, QtWidgets.QTableWidgetItem(str(self.line2[0][1])))
                self.coord_table.setItem(3, 0, QtWidgets.QTableWidgetItem(str(self.line2[1][0])))
                self.coord_table.setItem(3, 1, QtWidgets.QTableWidgetItem(str(self.line2[1][1])))

            # done setting
            self.setting_line = None
            self.temp_points = []
            self.status_label.setText("Coordinate set.")
            # redraw current frame to show lines
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if ok:
                self.show_frame(frame)

    def show_frame(self, frame, highlight_counts=None):
        # draw lines if exists
        vis = frame.copy()
        if self.line1 is not None:
            cv2.line(vis, self.line1[0], self.line1[1], (255, 0, 0), 2)
        if self.line2 is not None:
            cv2.line(vis, self.line2[0], self.line2[1], (0, 0, 255), 2)

        # convert to QImage and show
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(self.video_label.width(), self.video_label.height(), QtCore.Qt.KeepAspectRatio)
        self.video_label.setPixmap(pix)

    # ---------------------- Run / Cancel ----------------------
    def on_submit(self):
        if self.video_path is None:
            QtWidgets.QMessageBox.warning(self, "No video", "Please upload a video before running.")
            return
        if self.line1 is None or self.line2 is None:
            QtWidgets.QMessageBox.warning(self, "No lines", "Please set both Line 1 and Line 2 before running.")
            return

        # load model
        self.model_path = self.model_input.text().strip()
        try:
            self.status_label.setText("Loading model...")
            QtWidgets.QApplication.processEvents()
            self.model = YOLO(self.model_path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Model load error", str(e))
            return

        # reset counts
        self.entry_count = 0
        self.exit_count = 0
        self.tracker = CentroidTracker(max_distance=100, max_disappeared=40)

        # start processing thread
        self.stop_flag = False
        self.thread = threading.Thread(target=self.processing_loop, daemon=True)
        self.thread.start()
        self.status_label.setText("Running...")

    def on_cancel(self):
        self.stop_flag = True
        self.status_label.setText("Stopped")

    # ---------------------- Processing Loop ----------------------
    def processing_loop(self):
        cap = cv2.VideoCapture(self.video_path)
        fps_last = time.time()
        fps_avg = None

        # lines: we treat them as vertical, so get x positions by averaging points' x
        blue_x = int((self.line1[0][0] + self.line1[1][0]) / 2.0)
        red_x = int((self.line2[0][0] + self.line2[1][0]) / 2.0)

        # ensure blue is left and red is right — swap if needed
        if blue_x > red_x:
            blue_x, red_x = red_x, blue_x

        while not self.stop_flag:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.time()
            results = self.model(frame, verbose=False)  # single-frame inference
            # results can be a list-like, take first
            r = results[0]

            boxes = []  # [ (x1,y1,x2,y2, conf, cls) ]
            if r.boxes is not None and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy().astype(int)
                for bb, cf, cl in zip(xyxy, confs, clss):
                    # keep person only if model has classes
                    if hasattr(self.model, 'names') and self.model.names is not None:
                        if str(self.model.names[cl]).lower() != 'person':
                            continue
                    boxes.append((int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3]), float(cf), int(cl)))

            # compute bottom-center x for each box (BOX_BOTTOM trigger)
            input_centroids = []
            box_map = []  # list of boxes aligned to centroids
            for b in boxes:
                x1, y1, x2, y2, cf, cl = b
                cx = (x1 + x2) / 2.0
                by = y2
                input_centroids.append(cx)
                box_map.append(b)

            # update tracker
            updates = self.tracker.update(input_centroids)
            # updates: id -> centroid (new or matched)

            # Build mapping from object id to box/conf
            # We must match tracked centroids with boxes by proximity
            obj_to_box = {}
            for oid in self.tracker.objects.keys():
                ocx = self.tracker.objects[oid]
                # find closest box index
                best_i = None
                best_d = 1e9
                for i, c in enumerate(input_centroids):
                    d = abs(ocx - c)
                    if d < best_d:
                        best_d = d
                        best_i = i
                if best_i is not None and best_d < 200:
                    obj_to_box[oid] = box_map[best_i]

            counted_this_frame = set()

            # apply counting logic per tracked object
            for oid, data in list(self.tracker.info.items()):
                if oid not in self.tracker.objects:
                    continue
                prev_x = data['last_x']
                curr_x = self.tracker.objects[oid]

                # only count if not already counted
                if data.get('counted') is None:
                    # ENTRY: right -> left (prev_x > red and curr_x < blue)
                    if prev_x > red_x and curr_x < blue_x:
                        self.entry_count += 1
                        self.tracker.info[oid]['counted'] = 'entry'
                        counted_this_frame.add(oid)
                    # EXIT: left -> right
                    elif prev_x < blue_x and curr_x > red_x:
                        self.exit_count += 1
                        self.tracker.info[oid]['counted'] = 'exit'
                        counted_this_frame.add(oid)

            # draw visualization
            vis = frame.copy()
            # draw lines
            cv2.line(vis, (blue_x, 0), (blue_x, vis.shape[0]), (255, 0, 0), 2)
            cv2.line(vis, (red_x, 0), (red_x, vis.shape[0]), (0, 0, 255), 2)

            # Draw boxes and labels
            for oid, b in obj_to_box.items():
                x1, y1, x2, y2, cf, cl = b
                # highlight green if counted_this_frame
                if oid in counted_this_frame:
                    color = (0, 255, 0)
                else:
                    color = (0, 165, 255)  # orange-like
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                label = f"{oid} Person {cf:.2f}"
                cv2.putText(vis, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            # draw fps small
            fps = 1.0 / max(1e-6, time.time() - fps_last)
            fps_last = time.time()
            fps_avg = fps if fps_avg is None else (0.9 * fps_avg + 0.1 * fps)
            cv2.putText(vis, f"{fps_avg:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            # display counts
            total = self.entry_count - self.exit_count
            info_text = f"ENTRY: {self.entry_count}    EXIT: {self.exit_count}    TOTAL: {total}"
            cv2.putText(vis, info_text, (10, vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            # update UI
            self.info_entry.setText(f"ENTRY: {self.entry_count}")
            self.info_exit.setText(f"EXIT: {self.exit_count}")
            self.info_total.setText(f"TOTAL: {total}")

            # show frame in GUI
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            bytes_per_line = ch * w
            qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
            pix = QtGui.QPixmap.fromImage(qimg).scaled(self.video_label.width(), self.video_label.height(), QtCore.Qt.KeepAspectRatio)
            # use signal/slot to update GUI from thread
            QtCore.QMetaObject.invokeMethod(self.video_label, "setPixmap", QtCore.Qt.QueuedConnection, QtCore.Q_ARG(QtGui.QPixmap, pix))

        cap.release()
        self.status_label.setText("Done")

    # ---------------------- End class ----------------------


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = PeopleFlowApp()
    w.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
