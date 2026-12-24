"""Prepare a clean, deduplicated, multi-label stratified YOLOv8/YOLO11 dataset.

Reads from the original Kaggle archive without modifying it, sanitizes corrupt/degenerate
labels, removes exact SHA-256 duplicate images across splits, creates a zero-copy NTFS
hard-linked 82% / 12% / 6% stratified split covering all 12 classes in every split, and
applies train-only rare-class oversampling via NTFS hard links.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Dict, List, Set, Tuple

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SRC = Path(r"C:\Users\erene\Desktop\archive\military_object_dataset")
DEFAULT_DST = ROOT_DIR / "data" / "prepared_dataset"

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
NUM_CLASSES = 12
CLASS_NAMES: Dict[int, str] = {
    0: "camouflage_soldier",
    1: "weapon",
    2: "military_tank",
    3: "military_truck",
    4: "military_vehicle",
    5: "civilian",
    6: "soldier",
    7: "civilian_vehicle",
    8: "military_artillery",
    9: "trench",
    10: "military_aircraft",
    11: "military_warship",
}

# Rarest-first stratification order matching dataset audit (+ background -1 last)
STRATIFY_ORDER = [9, 5, 7, 8, 3, 1, 4, 11, 6, 0, 10, 2, -1]

# Train-only rare-class oversampling rules: class_id -> (multiplier, cap_total_train_imgs)
# None cap means apply multiplier across the entire class pool.
OVERSAMPLE_RULES: Dict[int, Tuple[float, int | None]] = {
    9: (8.0, 200),   # trench
    5: (7.0, 200),   # civilian
    7: (2.0, None),  # civilian_vehicle
    8: (2.0, None),  # military_artillery
    3: (1.5, None),  # military_truck
}


@dataclass
class SampleRecord:
    orig_split: str
    img_path: Path
    lbl_path: Path | None
    sha256: str
    clean_lines: List[str]
    classes: Set[int]
    malformed_lines: int
    dropped_oob_or_deg: int
    deduped_lines: int


def sanitize_label_file(lbl_path: Path | None) -> Tuple[List[str], Set[int], int, int, int]:
    """Parse and sanitize a single YOLO label file.

    Returns (clean_lines, present_classes, malformed_count, oob_or_degenerate_count, dedup_count).
    """
    if lbl_path is None or not lbl_path.is_file():
        return [], set(), 0, 0, 0

    raw = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return [], set(), 0, 0, 0

    clean_lines: List[str] = []
    seen_lines: Set[str] = set()
    classes: Set[int] = set()
    malformed = 0
    dropped = 0
    deduped = 0

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            malformed += 1
            continue
        try:
            cid_f = float(parts[0])
            cid = int(cid_f)
            xc, yc, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            malformed += 1
            continue

        if cid < 0 or cid >= NUM_CLASSES or cid != cid_f:
            dropped += 1
            continue

        if w <= 1e-4 or h <= 1e-4 or xc < 0.0 or xc > 1.0 or yc < 0.0 or yc > 1.0:
            dropped += 1
            continue

        # Clamp corners strictly inside [0.0, 1.0] and recompute center/size
        x1 = max(0.0, min(1.0, xc - w / 2.0))
        y1 = max(0.0, min(1.0, yc - h / 2.0))
        x2 = max(0.0, min(1.0, xc + w / 2.0))
        y2 = max(0.0, min(1.0, yc + h / 2.0))

        nw = x2 - x1
        nh = y2 - y1
        if nw <= 1e-4 or nh <= 1e-4:
            dropped += 1
            continue

        nxc = (x1 + x2) / 2.0
        nyc = (y1 + y2) / 2.0
        formatted = f"{cid} {nxc:.6f} {nyc:.6f} {nw:.6f} {nh:.6f}"
        if formatted in seen_lines:
            deduped += 1
            continue

        seen_lines.add(formatted)
        clean_lines.append(formatted)
        classes.add(cid)

    return clean_lines, classes, malformed, dropped, deduped


def _process_pair(args: Tuple[str, Path, Path | None]) -> SampleRecord:
    orig_split, img_path, lbl_path = args
    digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
    clean_lines, classes, malformed, dropped, deduped = sanitize_label_file(lbl_path)
    return SampleRecord(
        orig_split=orig_split,
        img_path=img_path,
        lbl_path=lbl_path,
        sha256=digest,
        clean_lines=clean_lines,
        classes=classes,
        malformed_lines=malformed,
        dropped_oob_or_deg=dropped,
        deduped_lines=deduped,
    )


def link_or_copy(src: Path, dst: Path) -> bool:
    """Create an NTFS hard link (returns True if hard-linked, False if copied)."""
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return True
    except OSError:
        shutil.copy2(src, dst)
        return False


def write_label(dst: Path, lines: List[str]) -> None:
    content = "\n".join(lines) + ("\n" if lines else "")
    dst.write_text(content, encoding="utf-8")


def summarize_split(records: List[SampleRecord]) -> Dict[str, object]:
    box_counts: Counter[int] = Counter()
    img_counts: Counter[int] = Counter()
    empty = 0
    for rec in records:
        if not rec.clean_lines:
            empty += 1
            continue
        for c in rec.classes:
            img_counts[c] += 1
        for line in rec.clean_lines:
            cid = int(line.split()[0])
            box_counts[cid] += 1
    return {
        "total_images": len(records),
        "empty_background_images": empty,
        "boxes_by_class": {CLASS_NAMES[i]: int(box_counts[i]) for i in range(NUM_CLASSES)},
        "images_by_class": {CLASS_NAMES[i]: int(img_counts[i]) for i in range(NUM_CLASSES)},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build clean stratified dataset for YOLO training.")
    parser.add_argument("--src", type=str, default=str(DEFAULT_SRC), help="Original Kaggle archive root.")
    parser.add_argument("--dst", type=str, default=str(DEFAULT_DST), help="Destination prepared dataset root.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splitting.")
    parser.add_argument("--workers", type=int, default=16, help="Thread count for hashing/label sanitization.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    src_root = Path(args.src)
    dst_root = Path(args.dst)
    rng = random.Random(args.seed)

    if not src_root.is_dir():
        print(f"Error: Source archive not found: {src_root}", file=sys.stderr)
        return 1

    print(f"[1/6] Scanning original archive: {src_root}")
    pairs: List[Tuple[str, Path, Path | None]] = []
    for split in ("train", "val", "test"):
        img_dir = src_root / split / "images"
        lbl_dir = src_root / split / "labels"
        if not img_dir.is_dir():
            print(f"Warning: Missing split dir: {img_dir}")
            continue
        for entry in os.scandir(img_dir):
            if not entry.is_file():
                continue
            p = Path(entry.path)
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_candidate = lbl_dir / f"{p.stem}.txt"
            pairs.append((split, p, lbl_candidate if lbl_candidate.is_file() else None))

    print(f"Found {len(pairs)} image files across original splits.")
    if not pairs:
        print("Error: No images found.", file=sys.stderr)
        return 1

    print(f"[2/6] Hashing images (SHA-256) and sanitizing labels with {args.workers} threads...")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(_process_pair, pairs))

    total_malformed = sum(r.malformed_lines for r in records)
    total_dropped = sum(r.dropped_oob_or_deg for r in records)
    total_dedup_lines = sum(r.deduped_lines for r in records)
    print(
        f"Sanitization stats: malformed_lines={total_malformed}, "
        f"dropped_oob_or_degenerate={total_dropped}, duplicate_lines_in_file={total_dedup_lines}"
    )

    print("[3/6] Deduplicating exact SHA-256 duplicate images across splits...")
    by_hash: Dict[str, List[SampleRecord]] = defaultdict(list)
    for rec in records:
        by_hash[rec.sha256].append(rec)

    unique_records: List[SampleRecord] = []
    dup_removed = 0
    for digest, group in by_hash.items():
        if len(group) > 1:
            dup_removed += len(group) - 1
        # Keep the copy with the most valid boxes (tie-break deterministically by split+name)
        best = max(group, key=lambda r: (len(r.clean_lines), r.orig_split == "train", r.img_path.name))
        unique_records.append(best)

    print(f"Unique images: {len(unique_records)} (removed {dup_removed} exact duplicate files).")

    print("[4/6] Running greedy rarest-class-first multi-label stratified split (82% / 12% / 6%)...")
    class_rank = {cid: idx for idx, cid in enumerate(STRATIFY_ORDER)}
    buckets: Dict[int, List[SampleRecord]] = defaultdict(list)
    for rec in unique_records:
        if not rec.classes:
            primary = -1
        else:
            primary = min(rec.classes, key=lambda c: class_rank.get(c, 999))
        buckets[primary].append(rec)

    split_records: Dict[str, List[SampleRecord]] = {"train": [], "val": [], "test": []}
    for key in STRATIFY_ORDER:
        grp = buckets.get(key, [])
        if not grp:
            continue
        rng.shuffle(grp)
        n = len(grp)
        if n >= 6:
            n_val = max(3, round(n * 0.12))
            n_test = max(2, round(n * 0.06))
            max_holdout = max(2, int(n * 0.40))
            while n_val + n_test > max_holdout and (n_val > 1 or n_test > 1):
                if n_val >= n_test and n_val > 1:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
        elif n >= 3:
            n_val = 1
            n_test = 1
        elif n == 2:
            n_val = 1
            n_test = 0
        else:
            n_val = 0
            n_test = 0

        split_records["val"].extend(grp[:n_val])
        split_records["test"].extend(grp[n_val : n_val + n_test])
        split_records["train"].extend(grp[n_val + n_test :])

    # Verify zero SHA-256 leakage
    train_hashes = {r.sha256 for r in split_records["train"]}
    val_hashes = {r.sha256 for r in split_records["val"]}
    test_hashes = {r.sha256 for r in split_records["test"]}
    assert not (train_hashes & val_hashes), "SHA-256 leakage detected between train and val!"
    assert not (train_hashes & test_hashes), "SHA-256 leakage detected between train and test!"
    assert not (val_hashes & test_hashes), "SHA-256 leakage detected between val and test!"

    # Verify all 12 classes appear in train, val, and test
    for sp in ("train", "val", "test"):
        present = set().union(*(r.classes for r in split_records[sp])) if split_records[sp] else set()
        missing_cls = sorted(set(range(NUM_CLASSES)) - present)
        if missing_cls:
            print(f"ERROR: Split '{sp}' is missing classes: {missing_cls}", file=sys.stderr)
            return 1

    print("[5/6] Materializing zero-copy NTFS hard-linked dataset + train-only rare-class oversampling...")
    if dst_root.exists():
        print(f"Cleaning previous prepared dataset at: {dst_root}")
        shutil.rmtree(dst_root)

    for sp in ("train", "val", "test"):
        (dst_root / sp / "images").mkdir(parents=True, exist_ok=True)
        (dst_root / sp / "labels").mkdir(parents=True, exist_ok=True)

    hardlink_count = 0
    copy_count = 0

    for sp in ("train", "val", "test"):
        img_out = dst_root / sp / "images"
        lbl_out = dst_root / sp / "labels"
        for rec in split_records[sp]:
            base_name = f"{rec.orig_split}_{rec.img_path.stem}"
            ext = rec.img_path.suffix.lower()
            is_hl = link_or_copy(rec.img_path, img_out / f"{base_name}{ext}")
            hardlink_count += int(is_hl)
            copy_count += int(not is_hl)
            write_label(lbl_out / f"{base_name}.txt", rec.clean_lines)

    # Train-only rare-class oversampling via NTFS hard links
    train_img_out = dst_root / "train" / "images"
    train_lbl_out = dst_root / "train" / "labels"
    train_base = split_records["train"]
    oversample_added: Dict[str, int] = {}
    extra_train_records: List[SampleRecord] = []

    for cid, (mult, cap_total) in OVERSAMPLE_RULES.items():
        pool = [r for r in train_base if cid in r.classes]
        if not pool:
            continue
        target_total = int(round(len(pool) * mult))
        if cap_total is not None:
            target_total = min(target_total, cap_total)
        # Never add fewer than 0 extras
        n_extra = max(0, target_total - len(pool))
        if n_extra == 0:
            continue

        # Assign repeats evenly with deterministic shuffle for fractional remainder
        full_reps = n_extra // len(pool)
        rem = n_extra % len(pool)
        order = list(pool)
        rng.shuffle(order)

        added_for_cid = 0
        for idx, rec in enumerate(order):
            reps = full_reps + (1 if idx < rem else 0)
            if reps <= 0:
                continue
            ext = rec.img_path.suffix.lower()
            for k in range(1, reps + 1):
                ov_stem = f"{rec.orig_split}_{rec.img_path.stem}_ov{cid}_{k}"
                is_hl = link_or_copy(rec.img_path, train_img_out / f"{ov_stem}{ext}")
                hardlink_count += int(is_hl)
                copy_count += int(not is_hl)
                write_label(train_lbl_out / f"{ov_stem}.txt", rec.clean_lines)
                extra_train_records.append(rec)
                added_for_cid += 1

        oversample_added[CLASS_NAMES[cid]] = added_for_cid

    # Write YAML configs
    prepared_yaml = {
        "path": ".",
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": NUM_CLASSES,
        "names": CLASS_NAMES,
    }
    prepared_yaml_path = dst_root / "data.yaml"
    with prepared_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(prepared_yaml, f, sort_keys=False, allow_unicode=True)

    project_yaml = {
        "train": "prepared_dataset/train/images",
        "val": "prepared_dataset/val/images",
        "test": "prepared_dataset/test/images",
        "nc": NUM_CLASSES,
        "names": CLASS_NAMES,
    }
    project_yaml_path = ROOT_DIR / "data" / "data.yaml"
    with project_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(project_yaml, f, sort_keys=False, allow_unicode=True)

    # Save audit summary JSON
    audit = {
        "source_archive": str(src_root),
        "destination": str(dst_root),
        "seed": args.seed,
        "original_total_images": len(records),
        "exact_duplicates_removed": dup_removed,
        "unique_images": len(unique_records),
        "sanitization": {
            "malformed_lines_skipped": total_malformed,
            "oob_or_degenerate_boxes_dropped": total_dropped,
            "duplicate_boxes_in_file_removed": total_dedup_lines,
        },
        "storage": {"hardlinks": hardlink_count, "copies": copy_count},
        "sha256_leakage": {"train_val": 0, "train_test": 0, "val_test": 0},
        "oversampling_added_train_instances": oversample_added,
        "splits_unique": {sp: summarize_split(split_records[sp]) for sp in ("train", "val", "test")},
        "train_with_oversampling": summarize_split(split_records["train"] + extra_train_records),
    }
    audit_path = dst_root / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[6/6] Dataset preparation COMPLETE!")
    print(f"  Hardlinks: {hardlink_count} | Copies: {copy_count}")
    print(f"  Oversampled train additions: {oversample_added}")
    for sp in ("train", "val", "test"):
        info = audit["splits_unique"][sp]
        print(f"  [{sp:5s} unique] {info['total_images']:5d} imgs | empty={info['empty_background_images']:3d}")
    print(f"  [train + ov  ] {audit['train_with_oversampling']['total_images']:5d} imgs")
    print("\n  Class image counts (train_unique -> train_ov | val | test):")
    tu = audit["splits_unique"]["train"]["images_by_class"]
    to = audit["train_with_oversampling"]["images_by_class"]
    vu = audit["splits_unique"]["val"]["images_by_class"]
    eu = audit["splits_unique"]["test"]["images_by_class"]
    for i in range(NUM_CLASSES):
        cname = CLASS_NAMES[i]
        print(f"    {i:2d} {cname:20s}: {tu[cname]:5d} -> {to[cname]:5d} | val={vu[cname]:4d} | test={eu[cname]:4d}")
    print(f"\n  Saved audit: {audit_path}")
    print(f"  Updated YAML: {project_yaml_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
