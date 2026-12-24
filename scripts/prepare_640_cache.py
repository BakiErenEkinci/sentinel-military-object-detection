"""Create a non-destructive 640px max-side baseline RGB JPEG mirror of the train split.

- Leaves the original dataset archive and data/prepared_dataset completely untouched.
- NTFS-hardlinks images already <= 640px (standard baseline RGB) and all label .txt files.
- Resizes images > 640px once with LANCZOS preserving aspect ratio (normalized YOLO labels stay exact).
- Writes data/data_640.yaml keeping val/test pointed at the original prepared_dataset splits
  for apples-to-apples metric comparability.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import sys
import time
from typing import Tuple

from PIL import Image, ImageOps
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT_DIR / "data" / "prepared_dataset"
DST_ROOT = ROOT_DIR / "data" / "prepared_dataset_640"
SRC_YAML = ROOT_DIR / "data" / "data.yaml"
DST_YAML = ROOT_DIR / "data" / "data_640.yaml"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _hardlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil

        shutil.copy2(src, dst)


def _process_one_image(args: Tuple[Path, Path, int, int]) -> Tuple[str, int, int, int]:
    """Process one training image. Returns (action, src_bytes, dst_bytes, exif_rotated)."""
    src, dst, max_side, quality = args
    src_bytes = src.stat().st_size
    if dst.exists() and dst.stat().st_size > 0:
        return ("skipped", src_bytes, dst.stat().st_size, 0)

    exif_rotated = 0
    with Image.open(src) as img:
        w, h = img.size
        mode = img.mode
        is_progressive = bool(img.info.get("progressive", False))
        exif = img.getexif() if hasattr(img, "getexif") else None
        orientation = exif.get(274, 1) if exif else 1

        if (
            max(w, h) <= max_side
            and mode == "RGB"
            and not is_progressive
            and orientation in (None, 1)
            and src.suffix.lower() == ".jpg"
        ):
            img.close()
            _hardlink_or_copy(src, dst)
            return ("hardlinked", src_bytes, dst.stat().st_size, 0)

        if orientation not in (None, 1):
            img = ImageOps.exif_transpose(img)
            exif_rotated = 1

        if img.mode != "RGB":
            img = img.convert("RGB")

        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            img = img.resize((nw, nh), Image.Resampling.LANCZOS)

        tmp_dst = dst.with_suffix(".tmp.jpg")
        img.save(
            tmp_dst,
            format="JPEG",
            quality=quality,
            subsampling=1,
            progressive=False,
            optimize=False,
        )
        os.replace(tmp_dst, dst)

    return ("resized", src_bytes, dst.stat().st_size, exif_rotated)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare 640px baseline RGB JPEG train mirror.")
    parser.add_argument("--max-side", type=int, default=640, help="Max image side in px (default: 640).")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality for resized images (default: 95).")
    parser.add_argument("--workers", type=int, default=8, help="Thread count (default: 8).")
    args = parser.parse_args()

    src_img_dir = SRC_ROOT / "train" / "images"
    src_lbl_dir = SRC_ROOT / "train" / "labels"
    dst_img_dir = DST_ROOT / "train" / "images"
    dst_lbl_dir = DST_ROOT / "train" / "labels"

    if not src_img_dir.is_dir() or not src_lbl_dir.is_dir():
        print(f"Error: Source dataset not found under {SRC_ROOT}", file=sys.stderr)
        return 1

    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # 1. Hardlink all label .txt files (normalized YOLO coords are invariant to aspect-preserving resize)
    lbl_files = [p for p in src_lbl_dir.iterdir() if p.is_file()]
    linked_lbls = 0
    for src_lbl in lbl_files:
        dst_lbl = dst_lbl_dir / src_lbl.name
        if not dst_lbl.exists():
            _hardlink_or_copy(src_lbl, dst_lbl)
            linked_lbls += 1
    print(f"[labels] Ready: {len(lbl_files)} label files ({linked_lbls} newly linked)")

    # 2. Process train images in bounded threads (low RAM, fast libjpeg C calls)
    img_files = sorted(p for p in src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    tasks = [(p, dst_img_dir / (p.stem + ".jpg"), args.max_side, args.quality) for p in img_files]

    counts = {"hardlinked": 0, "resized": 0, "skipped": 0, "errors": 0}
    exif_rotated_total = 0
    src_bytes_total = 0
    dst_bytes_total = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_process_one_image, t): t[0] for t in tasks}
        for idx, fut in enumerate(as_completed(futures), start=1):
            src_path = futures[fut]
            try:
                action, sb, db, er = fut.result()
                counts[action] += 1
                src_bytes_total += sb
                dst_bytes_total += db
                exif_rotated_total += er
            except Exception as exc:
                counts["errors"] += 1
                print(f"[warn] Failed on {src_path.name}: {exc}", file=sys.stderr)
            if idx % 2500 == 0 or idx == len(tasks):
                elapsed = time.time() - t0
                print(
                    f"[images] {idx}/{len(tasks)} | resized={counts['resized']} "
                    f"hardlinked={counts['hardlinked']} skipped={counts['skipped']} "
                    f"errors={counts['errors']} | {elapsed:.1f}s"
                )

    # 3. Write data/data_640.yaml keeping val/test pointing at original prepared_dataset
    src_cfg = yaml.safe_load(SRC_YAML.read_text(encoding="utf-8")) or {}
    new_cfg = {
        "train": "prepared_dataset_640/train/images",
        "val": src_cfg.get("val", "prepared_dataset/val/images"),
        "test": src_cfg.get("test", "prepared_dataset/test/images"),
        "nc": src_cfg.get("nc", 12),
        "names": src_cfg.get("names", {}),
    }
    DST_YAML.write_text(yaml.safe_dump(new_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    elapsed = time.time() - t0
    print(
        f"[done] {len(img_files)} train images prepared in {elapsed:.1f}s | "
        f"src={src_bytes_total/1e9:.2f}GB -> dst={dst_bytes_total/1e9:.2f}GB | "
        f"exif_rotated={exif_rotated_total} | yaml={DST_YAML}"
    )
    return 0 if counts["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
