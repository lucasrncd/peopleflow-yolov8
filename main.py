#!/usr/bin/env python3
"""
main.py — People counter (centroid only).

Deps: ultralytics>=8.2.0, opencv-python, numpy
Model: YOLOv8 (tracking via ByteTrack/StrongSORT from Ultralytics)

"""

import argparse
from collections import defaultdict
import time
import os

import cv2
import numpy as np
from ultralytics import YOLO


# ------------------------- Utils -------------------------

def side_of_line(p, a, b):
    """Signed side for point p relative to directed line a->b (cross product sign)."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def center_of_bbox(xyxy):
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def parse_line(line_str, frame_w, frame_h):
    if line_str:
        x1, y1, x2, y2 = map(int, line_str.split(","))
        return (x1, y1), (x2, y2)
    # Default: horizontal line at 60% height with 10% X margins
    y = int(0.6 * frame_h)
    m = int(0.1 * frame_w)
    return (m, y), (frame_w - m, y)


def draw_overlay(frame, a, b, counts, fps=None):
    """Overlay counting line, counts, and FPS only (no accuracy)."""
    # Line
    cv2.line(frame, a, b, (0, 255, 255), 2)
    cv2.circle(frame, a, 5, (0, 255, 255), -1)
    cv2.circle(frame, b, 5, (0, 255, 255), -1)

    # Counts
    text_main = f"IN: {counts['in']}  OUT: {counts['out']}  TOTAL: {counts['in'] + counts['out']}"
    cv2.putText(frame, text_main, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)

    # FPS
    if fps is not None:
        cv2.putText(frame, f"{fps:.1f} FPS", (frame.shape[1] - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


# ------------------------- Main -------------------------

def parse_args():
    p = argparse.ArgumentParser(description="People counter (centroid only)")
    p.add_argument("--weights", type=str, required=True, help="Path to .pt weights")
    p.add_argument("--source", type=str, default="0", help="Video path, RTSP/HTTP URL, or '0' for webcam")
    p.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    p.add_argument("--line", type=str, default=None, help="Counting line 'x1,y1,x2,y2'. Default auto.")
    p.add_argument("--show", action="store_true", help="Show live window")
    p.add_argument("--save", type=str, default=None, help="Save annotated video to this path")
    p.add_argument("--device", type=str, default=None, help="Device: 'cpu', 'mps', '0', '0,1', etc.")
    p.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Tracker YAML (ByteTrack/StrongSORT)")
    return p.parse_args()


def main():
    args = parse_args()

    # Open source once to get frame size + fps
    src = 0 if args.source == "0" else args.source
    cap_probe = cv2.VideoCapture(src)
    if not cap_probe.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")
    ok, sample = cap_probe.read()
    if not ok:
        raise RuntimeError("Failed to read a frame for size probing.")
    H, W = sample.shape[:2]
    cap_probe.release()

    a, b = parse_line(args.line, W, H)

    # Video writer
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, 30.0, (W, H))

    # Load model
    model = YOLO(args.weights)

    # Person class index (if multi-class model)
    person_class = None
    if hasattr(model, "names"):
        for k, v in model.names.items():
            if str(v).lower() == "person":
                person_class = int(k)
                break

    # Tracking & counting state
    prev_side = {}
    counts = defaultdict(int)
    fps_avg = None
    t_last = time.time()

    # Stream tracking
    for result in model.track(
        source=src,
        tracker=args.tracker,
        stream=True,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        classes=[person_class] if person_class is not None else None,
        persist=True,
        verbose=False
    ):
        frame = result.orig_img.copy()

        # FPS
        t_now = time.time()
        fps = 1.0 / max(1e-6, (t_now - t_last))
        fps_avg = fps if fps_avg is None else (0.9 * fps_avg + 0.1 * fps)
        t_last = t_now

        # Detections
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id
            clss = result.boxes.cls
            ids = ids.cpu().numpy().astype(int) if ids is not None else np.array([-1] * len(boxes))
            clss = clss.cpu().numpy().astype(int) if clss is not None else np.array([0] * len(boxes))

            for xyxy, tid, cls_idx in zip(boxes, ids, clss):
                if person_class is not None and cls_idx != person_class:
                    continue

                # Centroid
                c = center_of_bbox(xyxy)
                s = side_of_line(c, a, b)

                # Draw only centroid + tiny ID label
                cv2.circle(frame, (int(c[0]), int(c[1])), 5, (0, 255, 0), -1)
                if tid != -1:
                    cv2.putText(frame, str(tid), (int(c[0]) + 6, int(c[1]) - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                # Crossing detection
                if tid != -1:
                    if tid in prev_side:
                        prev = prev_side[tid]
                        if prev <= 0 < s or s <= 0 < prev:
                            nx, ny = (b[1] - a[1], -(b[0] - a[0]))
                            vx, vy = (c[0] - (a[0] + b[0]) / 2.0, c[1] - (a[1] + b[1]) / 2.0)
                            dir_score = nx * vx + ny * vy
                            if dir_score > 0:
                                counts["in"] += 1
                            else:
                                counts["out"] += 1
                    prev_side[tid] = s

        # Draw overlays (no accuracy)
        draw_overlay(frame, a, b, counts, fps=fps_avg)

        # Show / write
        if args.show:
            cv2.imshow("People Counter (Centroid)", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break
        if writer:
            writer.write(frame)

    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
