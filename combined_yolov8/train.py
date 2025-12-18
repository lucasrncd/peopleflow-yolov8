#!/usr/bin/env python3
"""
train.py — YOLOv8 Training Script for People Detection
Requirements: ultralytics>=8.2.0
Dataset Format: YOLO (data.yaml specifying train/val paths and class names)
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 for people detection")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to data.yaml (YOLO format)")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                        help="Base model to fine-tune (e.g., yolov8n.pt, yolov8s.pt). "
                             "Use 'yolov8n.yaml' to train from scratch.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (pixels)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--project", type=str, default="runs/train", help="Project directory")
    parser.add_argument("--name", type=str, default="people-counter", help="Run name")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: 'cpu', 'mps', '0', '0,1', etc. (default: auto)")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers")
    parser.add_argument("--freeze", type=int, default=0,
                        help="Number of layers to freeze (0 = none). "
                             "Try 10–20 for small datasets.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logs")
    return parser.parse_args()


def main():
    args = parse_args()

    # Ensure output directory exists
    out_dir = Path(args.project) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = YOLO(args.model)  # .pt = fine-tune, .yaml = train from scratch

    # Train
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        device=args.device,
        workers=args.workers,
        freeze=args.freeze,
        verbose=args.verbose,

        # Common tuning parameters
        lr0=0.01,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        mosaic=0.8,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4
    )

    # Output results
    best = Path(results.save_dir) / "weights" / "best.pt"
    last = Path(results.save_dir) / "weights" / "last.pt"

    print(f"\n Training complete!")
    print(f"Best weights: {best if best.exists() else 'Not found (training may have been interrupted)'}")
    print(f"Last weights: {last if last.exists() else 'Not found'}")


if __name__ == "__main__":
    main()



