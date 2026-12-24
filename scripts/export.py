"""CLI export script for Military Object Detection (YOLOv8)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a trained YOLOv8 military object detection model to deployment formats."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(ROOT_DIR / "models" / "best.pt"),
        help="Path to trained model weights .pt file (default: models/best.pt).",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="onnx",
        help="Target export format (e.g., onnx, torchscript, openvino, engine) (default: onnx).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Export input image size in pixels (default: 640).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        print(f"Error: Model weights file not found: {weights_path}", file=sys.stderr)
        return 1

    model = YOLO(str(weights_path))
    exported_path = model.export(format=args.format, imgsz=args.imgsz)
    print(f"Exported model ({args.format}) to: {exported_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
