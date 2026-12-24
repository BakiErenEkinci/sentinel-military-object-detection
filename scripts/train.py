"""CLI training script for Military Object Detection (YOLO11m / YOLOv8).

Supports OOM-safe batch fallback, baseline evaluation, cosine LR + data-centric
augmentations, automatic validation & promotion to models/best.pt + results/,
and optional detached server restart on completion.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List

# Constrain host memory & thread-pool arenas on Windows WDDM before importing torch/ultralytics
os.environ.setdefault("PIN_MEMORY", "False")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2

cv2.setNumThreads(1)

import torch
import yaml
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
RUNS_DIR = RESULTS_DIR / "runs"
PYTHON_EXE = sys.executable


def parse_args() -> argparse.Namespace:
    default_device = "0" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(
        description="Train a YOLO model on the Military Object Detection dataset."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(MODELS_DIR / "yolo11m.pt"),
        help="Path to base pretrained weights (default: models/yolo11m.pt).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT_DIR / "data" / "data.yaml"),
        help="Path to dataset YAML config (default: data/data.yaml).",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs (default: 40).")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size in px (default: 640).")
    parser.add_argument("--batch", type=int, default=4, help="Initial batch size (default: 4).")
    parser.add_argument("--nbs", type=int, default=64, help="Nominal batch size for grad accumulation (default: 64).")
    parser.add_argument(
        "--device",
        type=str,
        default=default_device,
        help=f"Compute device, e.g. '0' or 'cpu' (default: {default_device}).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="military_yolo11m_v2",
        help="Training run name (default: military_yolo11m_v2).",
    )
    parser.add_argument("--optimizer", type=str, default="SGD", help="Optimizer (default: SGD).")
    parser.add_argument("--lr0", type=float, default=0.002, help="Initial learning rate (default: 0.002).")
    parser.add_argument("--lrf", type=float, default=0.05, help="Final LR fraction (default: 0.05).")
    parser.add_argument("--warmup-epochs", type=float, default=1.0, help="Warmup epochs (default: 1.0).")
    parser.add_argument("--warmup-bias-lr", type=float, default=0.002, help="Warmup bias LR (default: 0.002).")
    parser.add_argument("--mosaic", type=float, default=0.0, help="Mosaic augmentation probability (default: 0.0).")
    parser.add_argument(
        "--cos-lr",
        dest="cos_lr",
        action="store_true",
        default=True,
        help="Use cosine learning rate schedule (default: True).",
    )
    parser.add_argument(
        "--no-cos-lr",
        dest="cos_lr",
        action="store_false",
        help="Disable cosine learning rate schedule.",
    )
    parser.add_argument(
        "--close-mosaic",
        type=int,
        default=0,
        help="Disable mosaic augmentation for last N epochs (default: 0).",
    )
    parser.add_argument(
        "--copy-paste",
        type=float,
        default=0.0,
        help="Copy-paste augmentation probability (default: 0.0).",
    )
    parser.add_argument("--mixup", type=float, default=0.0, help="MixUp probability (default: 0.0).")
    parser.add_argument("--erasing", type=float, default=0.1, help="Random erasing probability (default: 0.1).")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers (default: 0).")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (default: 10).")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from results/runs/<name>/weights/last.pt (or --weights).",
    )
    parser.add_argument(
        "--plots",
        dest="plots",
        action="store_true",
        default=False,
        help="Enable per-epoch training/validation plots (default: False to save Windows commit memory).",
    )
    parser.add_argument(
        "--no-plots",
        dest="plots",
        action="store_false",
        help="Disable per-epoch plots during training (final plots are still generated in --auto-deploy).",
    )
    parser.add_argument(
        "--gpu-offload",
        dest="gpu_offload",
        action="store_true",
        default=True,
        help="Use CUDA nvJPEG decode + GPU letterbox/augmentations for training (default: True on CUDA).",
    )
    parser.add_argument(
        "--no-gpu-offload",
        dest="gpu_offload",
        action="store_false",
        help="Disable GPU nvJPEG offload and use standard CPU OpenCV dataloader.",
    )
    parser.add_argument(
        "--eval-baseline",
        action="store_true",
        help="Evaluate existing models/best.pt on val split and save baseline_metrics.json before training.",
    )
    parser.add_argument(
        "--auto-deploy",
        action="store_true",
        help="Validate new best.pt on val & test; promote to models/best.pt and refresh results/ if improved.",
    )
    parser.add_argument(
        "--restart-servers",
        action="store_true",
        help="Restart detached FastAPI (8000) and Streamlit (8501) servers in a finally block.",
    )
    return parser.parse_args()


def validate_dataset_paths(data_path: Path) -> List[str]:
    with data_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_dir = Path(cfg["path"]) if cfg.get("path") else data_path.parent
    if not base_dir.is_absolute():
        base_dir = (data_path.parent / base_dir).resolve()

    missing: List[str] = []
    for split in ("train", "val"):
        rel = cfg.get(split)
        if not rel:
            missing.append(f"{split}: <missing key in {data_path}>")
            continue
        split_path = Path(rel)
        resolved = split_path if split_path.is_absolute() else (base_dir / split_path).resolve()
        if not resolved.is_dir():
            missing.append(f"{split}: {resolved}")
    return missing


def resolve_weights_path(weights_arg: str) -> Path:
    """Resolve pretrained weights path; download yolo11m.pt into models/ if missing."""
    weights_path = Path(weights_arg)
    if not weights_path.is_absolute():
        candidate = (ROOT_DIR / weights_path).resolve()
        if candidate.is_file():
            return candidate
        if weights_path.is_file():
            return weights_path.resolve()
        weights_path = candidate

    if weights_path.is_file():
        return weights_path

    if weights_path.name == "yolo11m.pt":
        print(f"[weights] {weights_path} not found locally; downloading pretrained yolo11m.pt...")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        temp_model = YOLO("yolo11m.pt")
        ckpt = Path(getattr(temp_model, "ckpt_path", "") or "yolo11m.pt")
        if ckpt.is_file() and ckpt.resolve() != weights_path.resolve():
            shutil.move(str(ckpt), str(weights_path))
        elif Path("yolo11m.pt").is_file() and Path("yolo11m.pt").resolve() != weights_path.resolve():
            shutil.move("yolo11m.pt", str(weights_path))
        return weights_path

    return weights_path


def extract_val_metrics(metrics_obj: Any, weights_label: str, split: str) -> Dict[str, Any]:
    """Extract clean scalar and per-class AP50 metrics from Ultralytics val() output."""
    box = metrics_obj.box
    names = getattr(metrics_obj, "names", {}) or {}
    ap50_per_class = getattr(box, "ap50", None)
    ap_class_index = getattr(box, "ap_class_index", None)

    per_class: Dict[str, float] = {}
    if ap50_per_class is not None and ap_class_index is not None:
        for idx, ap in zip(ap_class_index, ap50_per_class):
            cname = str(names.get(int(idx), f"class_{int(idx)}"))
            per_class[cname] = round(float(ap), 5)

    return {
        "weights": weights_label,
        "split": split,
        "precision": round(float(box.mp), 5),
        "recall": round(float(box.mr), 5),
        "mAP50": round(float(box.map50), 5),
        "mAP50_95": round(float(box.map), 5),
        "per_class_ap50": per_class,
    }


def evaluate_weights(
    weights_path: Path,
    data_path: Path,
    imgsz: int,
    batch: int,
    device: int | str,
    split: str = "val",
    plots: bool = False,
    project_dir: Path | None = None,
    eval_name: str | None = None,
) -> tuple[Dict[str, Any], Path | None]:
    model = YOLO(str(weights_path))
    val_kwargs: Dict[str, Any] = {
        "data": str(data_path),
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "split": split,
        "workers": 0,
        "plots": plots,
        "verbose": False,
    }
    if project_dir is not None and eval_name is not None:
        val_kwargs["project"] = str(project_dir)
        val_kwargs["name"] = eval_name
        val_kwargs["exist_ok"] = True
    metrics = model.val(**val_kwargs)
    save_dir = Path(getattr(metrics, "save_dir", "")) if getattr(metrics, "save_dir", None) else None
    extracted = extract_val_metrics(metrics, weights_path.name, split)
    del model, metrics
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return extracted, save_dir


def load_baseline_map50(run_dir: Path) -> float | None:
    baseline_path = run_dir / "baseline_metrics.json"
    if not baseline_path.is_file():
        return None
    try:
        payload = json.loads(baseline_path.read_text(encoding="utf-8"))
        val = payload.get("mAP50")
        return float(val) if val is not None else None
    except Exception:
        return None


def copy_eval_artifacts(run_dir: Path, extra_dirs: List[Path] | None = None) -> List[str]:
    """Copy results.csv and evaluation plots into results/ so UI telemetry updates automatically."""
    copied: List[str] = []
    results_csv = run_dir / "results.csv"
    if results_csv.is_file():
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(results_csv, RESULTS_DIR / "metrics.csv")
        copied.append("results/metrics.csv")
        try:
            from ultralytics.utils.plotting import plot_results

            plot_results(file=results_csv)
        except Exception as exc:
            print(f"[plots] Warning: plot_results skipped: {exc}", file=sys.stderr)

    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    patterns = [
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "Box*_curve.png",
        "labels*.jpg",
        "val_batch*_pred.jpg",
    ]
    search_dirs = [run_dir] + [d for d in (extra_dirs or []) if d and d.is_dir() and d != run_dir]
    seen_names: set[str] = set()
    for sdir in search_dirs:
        for pat in patterns:
            for src in sdir.glob(pat):
                if src.is_file() and src.name not in seen_names:
                    shutil.copy2(src, GRAPHS_DIR / src.name)
                    seen_names.add(src.name)
                    copied.append(f"results/graphs/{src.name}")
    return copied


def restart_detached_servers() -> None:
    """Launch hidden detached WMI processes for FastAPI (8000) and Streamlit (8501)."""
    if sys.platform != "win32":
        print("[servers] Skipping WMI detached restart on non-Windows platform.")
        return

    root_str = str(ROOT_DIR).replace("'", "''")
    py_str = str(PYTHON_EXE).replace("'", "''")

    ps_script = f"""
$ErrorActionPreference = 'SilentlyContinue'
foreach ($port in 8000, 8501) {{
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {{
        if ($c.OwningProcess -gt 0) {{
            Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
        }}
    }}
}}
Start-Sleep -Seconds 1
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{{ ShowWindow = [uint16]0 }}
$cmd1 = '"{py_str}" scripts/server.py --host 127.0.0.1 --port 8000'
$r1 = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{
    CommandLine = $cmd1
    CurrentDirectory = '{root_str}'
    ProcessStartupInformation = $si
}}
$cmd2 = '"{py_str}" -m streamlit run scripts/app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true'
$r2 = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{
    CommandLine = $cmd2
    CurrentDirectory = '{root_str}'
    ProcessStartupInformation = $si
}}
Write-Output "FastAPI PID=$($r1.ProcessId) Return=$($r1.ReturnValue)"
Write-Output "Streamlit PID=$($r2.ProcessId) Return=$($r2.ReturnValue)"
"""
    print("[servers] Restarting detached FastAPI (8000) and Streamlit (8501) servers...")
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if proc.stdout and proc.stdout.strip():
        print(proc.stdout.strip())
    if proc.stderr and proc.stderr.strip():
        print(f"[servers] stderr: {proc.stderr.strip()}", file=sys.stderr)


def build_batch_candidates(initial_batch: int) -> List[int]:
    candidates = [initial_batch, 4, 2, 1]
    deduped: List[int] = []
    for b in candidates:
        if b <= initial_batch and b >= 1 and b not in deduped:
            deduped.append(b)
    return deduped or [initial_batch]


def main() -> int:
    args = parse_args()
    torch.set_num_threads(2)
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = (ROOT_DIR / data_path).resolve()

    if not data_path.is_file():
        print(f"Error: Dataset config file not found: {data_path}", file=sys.stderr)
        return 1

    missing = validate_dataset_paths(data_path)
    if missing:
        print(
            "Error: Required dataset directories were not found:\n  "
            + "\n  ".join(missing)
            + "\nRun scripts/prepare_dataset.py or place datasets under data/ before training.",
            file=sys.stderr,
        )
        return 1

    run_dir = RUNS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = run_dir / "weights" / "last.pt"

    if args.resume and resume_ckpt.is_file():
        weights_path = resume_ckpt
    else:
        weights_path = resolve_weights_path(args.weights)
    if not weights_path.is_file():
        print(f"Error: Pretrained weights file not found: {weights_path}", file=sys.stderr)
        return 1

    device: int | str = int(args.device) if args.device.isdigit() else args.device

    model: YOLO | None = None
    exit_code = 0
    try:
        # Step 1: Optional baseline evaluation before training
        baseline_map50 = load_baseline_map50(run_dir)
        current_best = MODELS_DIR / "best.pt"
        if args.eval_baseline and current_best.is_file():
            print(f"[baseline] Evaluating current {current_best.name} on val split...")
            baseline, _ = evaluate_weights(
                current_best, data_path, imgsz=args.imgsz, batch=min(args.batch, 8), device=device, split="val"
            )
            (run_dir / "baseline_metrics.json").write_text(
                json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            baseline_map50 = float(baseline["mAP50"])
            print(
                f"[baseline] val mAP50={baseline['mAP50']:.4f} | mAP50-95={baseline['mAP50_95']:.4f} "
                f"| P={baseline['precision']:.4f} | R={baseline['recall']:.4f}"
            )

        # Step 2: OOM-safe training loop
        batch_candidates = build_batch_candidates(args.batch)
        trained_ok = False
        used_batch = args.batch
        do_resume = bool(args.resume and weights_path.name == "last.pt" and weights_path.is_file())

        for idx, batch_size in enumerate(batch_candidates):
            used_batch = batch_size
            print(
                f"[train] Starting run '{args.name}' | resume={do_resume} | weights={weights_path.name} | "
                f"epochs={args.epochs} | imgsz={args.imgsz} | batch={batch_size} | plots={args.plots} | "
                f"optimizer={args.optimizer} | lr0={args.lr0} | cos_lr={args.cos_lr}"
            )
            try:
                model = YOLO(str(weights_path))
                step_counter = {"n": 0}

                def _cleanup_epoch(_ctx: Any) -> None:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                def _cleanup_periodic(_trainer: Any) -> None:
                    step_counter["n"] += 1
                    if step_counter["n"] % 500 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                def _cap_val_batch(trainer: Any) -> None:
                    """Prevent Ultralytics from doubling val batch_size (batch*2) on commit-constrained Windows."""
                    try:
                        val_cap = min(batch_size, 4)
                        if getattr(trainer, "test_loader", None) is not None and getattr(
                            trainer.test_loader, "batch_size", 0
                        ) > val_cap:
                            trainer.test_loader = trainer.get_dataloader(
                                trainer.data[trainer.args.split],
                                batch_size=val_cap,
                                rank=-1,
                                mode="val",
                            )
                            if getattr(trainer, "validator", None) is not None:
                                trainer.validator.dataloader = trainer.test_loader
                    except Exception as cap_exc:
                        print(f"[val] Note: could not cap val batch size: {cap_exc}", file=sys.stderr)

                model.add_callback("on_pretrain_routine_end", _cap_val_batch)
                model.add_callback("on_train_batch_end", _cleanup_periodic)
                model.add_callback("on_train_epoch_end", _cleanup_epoch)
                model.add_callback("on_val_end", _cleanup_epoch)
                model.add_callback("on_fit_epoch_end", _cleanup_epoch)

                trainer_cls = None
                if args.gpu_offload and device != "cpu" and torch.cuda.is_available():
                    from gpu_pipeline import GpuOffloadDetectionTrainer, is_cuda_nvjpeg_available

                    if is_cuda_nvjpeg_available():
                        trainer_cls = GpuOffloadDetectionTrainer
                        print("[train] GPU offload enabled: CUDA nvJPEG decode + GPU letterbox & augmentations")
                    else:
                        print("[train] Warning: CUDA nvJPEG unavailable; falling back to CPU dataloader.")

                if do_resume:
                    resume_kwargs: Dict[str, Any] = dict(
                        resume=True,
                        data=str(data_path),
                        imgsz=args.imgsz,
                        batch=batch_size,
                        device=device,
                        workers=args.workers,
                        cache=False,
                        plots=args.plots,
                        patience=args.patience,
                        save_dir=str(run_dir),
                    )
                    if trainer_cls is not None:
                        resume_kwargs["trainer"] = trainer_cls
                    model.train(**resume_kwargs)
                else:
                    train_kwargs: Dict[str, Any] = dict(
                        data=str(data_path),
                        epochs=args.epochs,
                        imgsz=args.imgsz,
                        batch=batch_size,
                        nbs=args.nbs,
                        device=device,
                        project=str(RUNS_DIR),
                        name=args.name,
                        optimizer=args.optimizer,
                        lr0=args.lr0,
                        lrf=args.lrf,
                        cos_lr=args.cos_lr,
                        warmup_epochs=args.warmup_epochs,
                        warmup_bias_lr=args.warmup_bias_lr,
                        weight_decay=0.0005,
                        momentum=0.937,
                        mosaic=args.mosaic,
                        close_mosaic=args.close_mosaic,
                        copy_paste=args.copy_paste,
                        mixup=args.mixup,
                        erasing=args.erasing,
                        hsv_h=0.015,
                        hsv_s=0.6,
                        hsv_v=0.4,
                        degrees=5.0,
                        translate=0.1,
                        scale=0.5,
                        fliplr=0.5,
                        amp=True,
                        cache=False,
                        plots=args.plots,
                        exist_ok=True,
                        workers=args.workers,
                        patience=args.patience,
                        verbose=True,
                    )
                    if trainer_cls is not None:
                        train_kwargs["trainer"] = trainer_cls
                    model.train(**train_kwargs)
                trained_ok = True
                break
            except torch.OutOfMemoryError as exc:
                print(
                    f"[train] CUDA OOM at batch={batch_size}: {exc}",
                    file=sys.stderr,
                )
                model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if idx + 1 >= len(batch_candidates):
                    raise
                print(f"[train] Retrying with smaller batch={batch_candidates[idx + 1]}...")

        # Release full trainer graph & CUDA allocator before post-eval / subprocess server launch
        model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if not trained_ok:
            print("Error: Training did not complete.", file=sys.stderr)
            return 1

        # Step 3: Post-training evaluation & optional auto-deployment
        new_best = run_dir / "weights" / "best.pt"
        new_last = run_dir / "weights" / "last.pt"
        if args.auto_deploy and new_best.is_file():
            print(f"[eval] Validating trained model {new_best} on val & test splits...")
            val_metrics, val_save_dir = evaluate_weights(
                new_best,
                data_path,
                imgsz=args.imgsz,
                batch=min(max(used_batch, 2), 4),
                device=device,
                split="val",
                plots=True,
                project_dir=RUNS_DIR,
                eval_name=f"{args.name}_val_plots",
            )
            test_metrics, _ = evaluate_weights(
                new_best,
                data_path,
                imgsz=args.imgsz,
                batch=min(max(used_batch, 2), 4),
                device=device,
                split="test",
                plots=False,
            )

            # Always export yolo11m_best.pt so both UIs can select the new YOLO11m checkpoint
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(new_best, MODELS_DIR / "yolo11m_best.pt")

            final_payload = {
                "run_name": args.name,
                "used_batch": used_batch,
                "baseline_val_map50": baseline_map50,
                "val": val_metrics,
                "test": test_metrics,
                "promoted": False,
            }

            should_promote = baseline_map50 is None or val_metrics["mAP50"] > baseline_map50
            print(
                f"[eval] NEW val mAP50={val_metrics['mAP50']:.4f} (baseline={baseline_map50}) | "
                f"test mAP50={test_metrics['mAP50']:.4f} | promote={should_promote}"
            )

            if should_promote:
                backup_path = MODELS_DIR / "best_yolov8m_v1_backup.pt"
                if current_best.is_file() and not backup_path.is_file():
                    shutil.copy2(current_best, backup_path)
                    print(f"[deploy] Backed up previous best.pt -> {backup_path}")

                shutil.copy2(new_best, MODELS_DIR / "best.pt")
                if new_last.is_file():
                    shutil.copy2(new_last, MODELS_DIR / "last.pt")

                copied_artifacts = copy_eval_artifacts(run_dir, extra_dirs=[val_save_dir] if val_save_dir else None)
                final_payload["promoted"] = True
                final_payload["copied_artifacts"] = copied_artifacts
                print(
                    f"[deploy] Promoted new model -> models/best.pt & models/yolo11m_best.pt; "
                    f"updated {len(copied_artifacts)} telemetry artifacts."
                )
            else:
                print(
                    "[deploy] New val mAP50 did not beat baseline; keeping existing models/best.pt "
                    f"(also saved models/yolo11m_best.pt). New weights remain at {new_best}"
                )

            (run_dir / "final_metrics.json").write_text(
                json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    except Exception as exc:
        print(f"Error during training pipeline: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.restart_servers:
            restart_detached_servers()

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
