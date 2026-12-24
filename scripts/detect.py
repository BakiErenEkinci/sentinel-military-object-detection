"""CLI inference script for Military Object Detection (YOLOv8)."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    default_device = "0" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 military object detection inference on images or directories."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=str(ROOT_DIR / "data" / "test_images"),
        help="Path to an image file or directory of images (default: data/test_images).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(ROOT_DIR / "models" / "best.pt"),
        help="Path to YOLOv8 model weights .pt file (default: models/best.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size in pixels (default: 640).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=default_device,
        help=f"Compute device, e.g. '0' or 'cpu' (default: {default_device}).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(ROOT_DIR / "results" / "predictions"),
        help="Directory to save annotated prediction images (default: results/predictions).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    source_path = Path(args.source)
    weights_path = Path(args.weights)
    save_dir = Path(args.save_dir).resolve()

    if not weights_path.is_file():
        print(f"Error: Model weights file not found: {weights_path}", file=sys.stderr)
        return 1

    if not source_path.exists():
        print(f"Error: Input source path does not exist: {source_path}", file=sys.stderr)
        return 1

    save_dir.parent.mkdir(parents=True, exist_ok=True)
    device: int | str = int(args.device) if args.device.isdigit() else args.device

    model = YOLO(str(weights_path))
    results = model.predict(
        source=str(source_path),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=device,
        save=True,
        project=str(save_dir.parent),
        name=save_dir.name,
        exist_ok=True,
        verbose=False,
    )

    print(f"Processed {len(results)} image(s) using {weights_path.name} on device={device}.")
    for result in results:
        image_name = Path(result.path).name
        if result.boxes is not None and len(result.boxes) > 0:
            cls_ids = [int(c) for c in result.boxes.cls.tolist()]
            counts = Counter(result.names[cid] for cid in cls_ids)
            summary = ", ".join(f"{name}: {count}" for name, count in sorted(counts.items()))
            print(f"  - {image_name}: {len(cls_ids)} detection(s) [{summary}]")
        else:
            print(f"  - {image_name}: 0 detections")

    if results:
        print(f"Inference results saved to: {results[0].save_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
