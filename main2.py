#!/usr/bin/env python3
"""
main2.py — People detection, tracking + entry/exit counting using two vertical center lines.

Usage example:
python main2.py --weights "path/to/best.pt" --source "path/to/video.mp4" --device 0 --show --save "out.mp4"
"""
import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="People detection + simple entry/exit counting")
    p.add_argument("--weights", type=str, required=True, help="Path to YOLO weights (.pt)")
    p.add_argument("--source", type=str, default="0", help="Path to video or '0' for webcam")
    p.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    p.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Tracker config (bytetrack/strongsort)")
    p.add_argument("--show", action="store_true", help="Show video window")
    p.add_argument("--save", type=str, default=None, help="Path to save output video")
    p.add_argument("--device", type=str, default=None, help="Device to use (e.g. 0, cpu, mps)")
    return p.parse_args()


def main():
    args = parse_args()
    src = 0 if args.source == "0" else args.source

    # Probe source for frame dimensions
    cap_probe = cv2.VideoCapture(src)
    if not cap_probe.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")
    ok, sample = cap_probe.read()
    cap_probe.release()
    if not ok:
        raise RuntimeError("Failed to read a frame for probing.")
    H, W = sample.shape[:2]

    # Video writer if requested
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, 30.0, (W, H))

    # Load model
    model = YOLO(args.weights)

    # Person class index (if multi-class)
    person_class = None
    if hasattr(model, "names"):
        for k, v in model.names.items():
            if str(v).lower() == "person":
                person_class = int(k)
                break

    # Lines (center vertical, close to each other)
    center_x = W // 2
    line_offset = 25  # half-spacing from center; total gap is 2*line_offset
    blue_line_x = center_x - line_offset  # left (BLUE)
    red_line_x = center_x + line_offset   # right (RED)

    # Counting and tracking memory
    entry_count = 0
    exit_count = 0

    # track_memory structure:
    # id -> { 'last_x': float, 'counted': None|'entry'|'exit', 'last_seen': int }
    track_memory = {}

    # Purge config: if an ID not seen for this many frames, forget it (so it can be counted again later)
    max_missed_frames = 50

    fps_avg = None
    t_last = time.time()
    frame_idx = -1

    # Start streaming with tracker (so we have stable ids)
    for result in model.track(
        source=src,
        tracker=args.tracker,
        stream=True,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        classes=[person_class] if person_class is not None else None,
        persist=True,
        verbose=False,
    ):
        frame_idx += 1
        frame = result.orig_img.copy()

        # FPS smoothing
        t_now = time.time()
        fps = 1.0 / max(1e-6, (t_now - t_last))
        fps_avg = fps if fps_avg is None else (0.9 * fps_avg + 0.1 * fps)
        t_last = t_now

        # Draw vertical lines
        cv2.line(frame, (blue_line_x, 0), (blue_line_x, H), (255, 0, 0), 2)  # BLUE (left)
        cv2.line(frame, (red_line_x, 0), (red_line_x, H), (0, 0, 255), 2)    # RED (right)

        # Process detections
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id
            clss = result.boxes.cls

            ids = ids.cpu().numpy().astype(int) if ids is not None else np.array([-1] * len(boxes))
            clss = clss.cpu().numpy().astype(int) if clss is not None else np.array([0] * len(boxes))

            seen_ids = set()

            for xyxy, tid, cls_idx in zip(boxes, ids, clss):
                if person_class is not None and cls_idx != person_class:
                    continue

                x1, y1, x2, y2 = map(int, xyxy)
                cx = (x1 + x2) / 2.0

                seen_ids.add(tid)

                # Draw green bounding box and 'Person' label (no ID on-screen)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, "Person", (x1, max(0, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                # Initialize memory if new
                if tid not in track_memory:
                    track_memory[tid] = {'last_x': cx, 'counted': None, 'last_seen': frame_idx}
                    continue

                mem = track_memory[tid]
                prev_x = mem['last_x']

                # Counting logic:
                # ENTRY: previously on the right of RED line (prev_x > red) and now on the left of BLUE line (cx < blue)
                if mem['counted'] is None:
                    if prev_x > red_line_x and cx < blue_line_x:
                        entry_count += 1
                        mem['counted'] = 'entry'
                    # EXIT: previously on the left of BLUE line and now on the right of RED line
                    elif prev_x < blue_line_x and cx > red_line_x:
                        exit_count += 1
                        mem['counted'] = 'exit'

                # Update last_x and last_seen
                mem['last_x'] = cx
                mem['last_seen'] = frame_idx

            # Purge memory for IDs not seen recently (allows re-count if same person leaves and returns)
            for tid in list(track_memory.keys()):
                if tid not in seen_ids:
                    # if unseen for too long, delete so future re-appearance can be counted again
                    if frame_idx - track_memory[tid]['last_seen'] > max_missed_frames:
                        del track_memory[tid]

        # Draw small FPS (top-left) — small font as requested
        cv2.putText(frame, f"{fps_avg:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Display ENTRY / EXIT / TOTAL at bottom-left aligned to FPS (white, same font size)
        total = entry_count - exit_count
        info_text = f"ENTRY: {entry_count}    EXIT: {exit_count}    TOTAL: {total}"
        cv2.putText(frame, info_text, (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Show / save
        if args.show:
            cv2.imshow("PeopleFlow - Entry/Exit", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break
        if writer:
            writer.write(frame)

    # Cleanup
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
