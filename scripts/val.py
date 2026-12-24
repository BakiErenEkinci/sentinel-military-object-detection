"""CLI validation script for Military Object Detection (YOLOv8)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import yaml
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    default_device = "0" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(
        description="Evaluate a trained YOLOv8 military object detection model on a dataset split."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(ROOT_DIR / "models" / "best.pt"),
        help="Path to model weights .pt file (default: models/best.pt).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT_DIR / "data" / "data.yaml"),
        help="Path to dataset YAML config (default: data/data.yaml).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Validation image size in pixels (default: 640).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Validation batch size (default: 8).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="Confidence threshold for validation (default: 0.001).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate (default: val).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=default_device,
        help=f"Compute device, e.g. '0' or 'cpu' (default: {default_device}).",
    )
    return parser.parse_args()


def resolve_split_dir(data_path: Path, split: str) -> Path | None:
    with data_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    split_rel = cfg.get(split)
    if not split_rel:
        return None

    base_dir = Path(cfg["path"]) if cfg.get("path") else data_path.parent
    if not base_dir.is_absolute():
        base_dir = (data_path.parent / base_dir).resolve()

    split_path = Path(split_rel)
    return split_path if split_path.is_absolute() else (base_dir / split_path).resolve()


def main() -> int:
    args = parse_args()

    weights_path = Path(args.weights)
    data_path = Path(args.data)

    if not weights_path.is_file():
        print(f"Error: Model weights file not found: {weights_path}", file=sys.stderr)
        return 1

    if not data_path.is_file():
        print(f"Error: Dataset config file not found: {data_path}", file=sys.stderr)
        return 1

    split_dir = resolve_split_dir(data_path, args.split)
    if split_dir is None:
        print(
            f"Error: Split '{args.split}' is not defined in {data_path}.",
            file=sys.stderr,
        )
        return 1

    has_images = split_dir.is_dir() and any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in split_dir.iterdir()
    )
    if not has_images:
        print(
            f"Validation dataset split '{args.split}' not found or empty at: {split_dir}\n"
            f"The full validation dataset is not bundled in this repository due to size.\n"
            f"To run validation, download the Kaggle Military Assets Dataset (12 classes, YOLOv8 format)\n"
            f"and place validation images/labels under:\n"
            f"  - {ROOT_DIR / 'data' / 'val' / 'images'}\n"
            f"  - {ROOT_DIR / 'data' / 'val' / 'labels'}\n"
            f"Exiting cleanly without running validation."
        )
        return 0

    device: int | str = int(args.device) if args.device.isdigit() else args.device
    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_path),
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        split=args.split,
        device=device,
        project=str(ROOT_DIR / "results" / "val"),
        name=f"eval_{args.split}",
        exist_ok=True,
    )

    print("\nValidation Metrics Summary:")
    print(f"  mAP50     : {metrics.box.map50:.4f}")
    print(f"  mAP50-95  : {metrics.box.map:.4f}")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
