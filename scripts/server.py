"""FastAPI backend server for SENTINEL Military Object Detection Console."""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
SAMPLES_DIR = ROOT_DIR / "data" / "test_images"
RESULTS_DIR = ROOT_DIR / "results"
METRICS_CSV = RESULTS_DIR / "metrics.csv"
GRAPHS_DIR = RESULTS_DIR / "graphs"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
WEB_DIR = ROOT_DIR / "web"

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif"}
ALLOWED_IMGSZ = {320, 480, 640, 960, 1280}

CUDA_AVAILABLE: bool = torch.cuda.is_available()
if CUDA_AVAILABLE:
    torch.backends.cudnn.benchmark = True
DEVICE: Any = 0 if CUDA_AVAILABLE else "cpu"
DEVICE_NAME: str = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else "CPU"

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

THREAT_CATEGORIES: Dict[str, set[int]] = {
    "heavy_armor_artillery": {2, 3, 4, 8},
    "air_naval": {10, 11},
    "personnel_weapons": {0, 1, 6, 9},
    "civilian": {5, 7},
}

CLASS_TO_CATEGORY: Dict[int, str] = {
    cid: cat for cat, cids in THREAT_CATEGORIES.items() for cid in cids
}

MODEL_DESCRIPTIONS: Dict[str, str] = {
    "best.pt": "Aktif en iyi dogrulama mAP agirligi (12 Askeri Sinif)",
    "yolo11m_best.pt": "YOLO11m egitilmis en iyi agirlik (C3k2 + C2PSA - 12 Sinif)",
    "best_yolov8m_v1_backup.pt": "Onceki surum YOLOv8m yedek agirligi (v1.0 - %54.6 mAP50)",
    "last.pt": "Son egitim epoch agirligi",
    "yolo11m.pt": "Temel YOLO11m COCO on-egitimli agirlik",
    "yolov8m.pt": "Temel YOLOv8m COCO on-egitimli agirlik",
}

GRAPH_LABELS: Dict[str, str] = {
    "results.png": "Egitim ve Dogrulama Metrik Ozeti",
    "confusion_matrix_normalized.png": "Normalize Karisiklik Matrisi",
    "confusion_matrix.png": "Karisiklik Matrisi",
    "BoxPR_curve.png": "Precision-Recall (PR) Egrisi",
    "BoxF1_curve.png": "F1-Guven Egrisi",
    "BoxP_curve.png": "Precision-Guven Egrisi",
    "BoxR_curve.png": "Recall-Guven Egrisi",
    "labels.jpg": "Veri Seti Sinif Dagilimi ve Etiketler",
    "labels_correlogram.jpg": "Etiket Korelogrami",
}

_MODEL_CACHE: Dict[str, YOLO] = {}
_MODEL_LOCK = threading.Lock()
# Single dedicated worker thread keeps PyTorch's thread-local cuDNN handle and
# benchmark cache warm across async requests and TestClient portals.
_INFERENCE_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sentinel-gpu")


def _get_available_model_paths() -> Dict[str, Path]:
    """Return mapping of whitelisted .pt filenames directly inside MODELS_DIR."""
    if not MODELS_DIR.is_dir():
        return {}
    models = {
        p.name: p
        for p in MODELS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".pt"
    }
    priority = {"best.pt": 0, "last.pt": 1, "yolov8m.pt": 2}
    return dict(sorted(models.items(), key=lambda item: (priority.get(item[0], 99), item[0])))


def _list_available_models() -> List[Dict[str, Any]]:
    """Return metadata for whitelisted model files."""
    items: List[Dict[str, Any]] = []
    for name, path in _get_available_model_paths().items():
        size_mb = round(path.stat().st_size / (1024 * 1024), 2)
        items.append(
            {
                "name": name,
                "size_mb": size_mb,
                "description": MODEL_DESCRIPTIONS.get(name, f"YOLOv8 model ({name})"),
            }
        )
    return items


def _load_and_warm_model(weight_path: Path) -> YOLO:
    """Load, fuse, and warm up a YOLO model on the dedicated inference thread."""
    loaded = YOLO(str(weight_path))
    loaded.fuse()
    warmup_sample = SAMPLES_DIR / "dvids_image_8041648.jpg"
    with torch.inference_mode():
        loaded.predict(
            np.zeros((640, 640, 3), dtype=np.uint8),
            imgsz=640,
            device=DEVICE,
            half=CUDA_AVAILABLE,
            rect=False,
            verbose=False,
        )
        if warmup_sample.is_file():
            with Image.open(warmup_sample) as sample_img:
                loaded.predict(
                    sample_img.convert("RGB"),
                    imgsz=640,
                    device=DEVICE,
                    half=CUDA_AVAILABLE,
                    rect=False,
                    verbose=False,
                )
    return loaded


def _get_model(model_name: str) -> YOLO:
    """Thread-safe lazy loader for whitelisted YOLO weights."""
    if not model_name or "/" in model_name or "\\" in model_name or ".." in model_name:
        raise HTTPException(status_code=400, detail=f"Gecersiz model adi: {model_name}")

    available = _get_available_model_paths()
    if model_name not in available:
        raise HTTPException(
            status_code=400,
            detail=f"Bilinmeyen model '{model_name}'. Gecerli modeller: {list(available.keys())}",
        )

    with _MODEL_LOCK:
        if model_name not in _MODEL_CACHE:
            _MODEL_CACHE[model_name] = _INFERENCE_EXECUTOR.submit(
                _load_and_warm_model, available[model_name]
            ).result()
        return _MODEL_CACHE[model_name]


def _parse_classes_param(classes_raw: str) -> Optional[List[int]]:
    """Parse optional comma-separated class IDs string."""
    stripped = (classes_raw or "").strip()
    if not stripped:
        return None
    parsed: List[int] = []
    for part in stripped.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            cid = int(token)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail=f"Gecersiz sinif ID degeri: '{token}'"
            ) from exc
        if cid not in CLASS_NAMES:
            raise HTTPException(
                status_code=400, detail=f"Tanimsiz sinif ID: {cid} (0-11 arasi olmali)"
            )
        if cid not in parsed:
            parsed.append(cid)
    return parsed or None


def _safe_stem(name: str) -> str:
    """Sanitize filename stem for saved prediction output."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._-")
    return cleaned or "capture"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm default best.pt weights on startup so the first request hits a warm GPU."""
    if "best.pt" in _get_available_model_paths():
        _get_model("best.pt")
    yield


app = FastAPI(
    title="SENTINEL Military Object Detection API",
    version="1.0.0",
    description="Tactical YOLOv8 aerial and ground military object detection API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    """Return service health, hardware info, available models, and class map."""
    available = _list_available_models()
    default_model = "best.pt" if any(m["name"] == "best.pt" for m in available) else (
        available[0]["name"] if available else "best.pt"
    )
    return {
        "status": "ok",
        "device": DEVICE_NAME,
        "cuda_available": CUDA_AVAILABLE,
        "default_model": default_model,
        "available_models": available,
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
    }


@app.get("/api/samples")
def get_samples() -> Dict[str, Any]:
    """List sample reconnaissance images from data/test_images/."""
    if not SAMPLES_DIR.is_dir():
        return {"samples": []}

    files = sorted(
        (
            p
            for p in SAMPLES_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
        ),
        key=lambda p: p.name.lower(),
    )
    return {
        "samples": [
            {
                "filename": p.name,
                "url": f"/samples/{p.name}",
                "label": p.stem,
            }
            for p in files
        ]
    }


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    """Parse results/metrics.csv and list evaluation graphs from results/graphs/."""
    history: List[Dict[str, Any]] = []
    if METRICS_CSV.is_file():
        with METRICS_CSV.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames:
                clean_fields = [f.strip() for f in reader.fieldnames]
                for raw_row in reader:
                    row = {
                        clean_fields[idx]: (val.strip() if val is not None else "")
                        for idx, val in enumerate(raw_row.values())
                        if idx < len(clean_fields)
                    }
                    if not row.get("epoch"):
                        continue
                    history.append(
                        {
                            "epoch": int(float(row["epoch"])),
                            "train_box_loss": round(float(row["train/box_loss"]), 5),
                            "train_cls_loss": round(float(row["train/cls_loss"]), 5),
                            "val_box_loss": round(float(row["val/box_loss"]), 5),
                            "precision": round(float(row["metrics/precision(B)"]), 5),
                            "recall": round(float(row["metrics/recall(B)"]), 5),
                            "map50": round(float(row["metrics/mAP50(B)"]), 5),
                            "map50_95": round(float(row["metrics/mAP50-95(B)"]), 5),
                        }
                    )

    if history:
        best_row = max(history, key=lambda r: r["map50"])
        summary = {
            "total_epochs": len(history),
            "best_epoch": best_row["epoch"],
            "best_map50": round(max(r["map50"] for r in history), 5),
            "best_map50_95": round(max(r["map50_95"] for r in history), 5),
            "best_precision": round(max(r["precision"] for r in history), 5),
            "best_recall": round(max(r["recall"] for r in history), 5),
        }
    else:
        summary = {
            "total_epochs": 0,
            "best_epoch": 0,
            "best_map50": 0.0,
            "best_map50_95": 0.0,
            "best_precision": 0.0,
            "best_recall": 0.0,
        }

    graphs: List[Dict[str, str]] = []
    if GRAPHS_DIR.is_dir():
        priority_order = list(GRAPH_LABELS.keys())

        def _graph_sort_key(path: Path) -> tuple[int, str]:
            idx = priority_order.index(path.name) if path.name in priority_order else 999
            return (idx, path.name.lower())

        graph_files = sorted(
            (
                p
                for p in GRAPHS_DIR.iterdir()
                if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
            ),
            key=_graph_sort_key,
        )
        for p in graph_files:
            graphs.append(
                {
                    "name": GRAPH_LABELS.get(p.name, p.stem.replace("_", " ").title()),
                    "filename": p.name,
                    "url": f"/graphs/{p.name}",
                }
            )

    return {
        "summary": summary,
        "history": history,
        "graphs": graphs,
    }


@app.post("/api/detect")
async def post_detect(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    imgsz: int = Form(640),
    model_name: str = Form("best.pt"),
    classes: str = Form(""),
) -> Dict[str, Any]:
    """Run YOLOv8 military object detection on an uploaded file or sample image."""
    model = _get_model(model_name)
    parsed_classes = _parse_classes_param(classes)

    conf_clamped = max(0.05, min(0.95, float(conf)))
    iou_clamped = max(0.10, min(0.95, float(iou)))
    if imgsz not in ALLOWED_IMGSZ:
        raise HTTPException(
            status_code=400,
            detail=f"Gecersiz imgsz={imgsz}. Desteklenen degerler: {sorted(ALLOWED_IMGSZ)}",
        )

    has_upload = file is not None and bool(file.filename)
    sample_clean = (sample_name or "").strip()

    if not has_upload and not sample_clean:
        raise HTTPException(
            status_code=400,
            detail="Yuklenen bir gorsel (file) veya ornek adi (sample_name) saglanmalidir.",
        )

    source_image_url: Optional[str] = None
    if has_upload and file is not None:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Yuklenen gorsel dosyasi bos.")
        try:
            opened = Image.open(io.BytesIO(raw_bytes))
            transposed = ImageOps.exif_transpose(opened)
            pil_img = (transposed if transposed is not None else opened).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400, detail="Yuklenen dosya gecerli bir gorsel olarak acilamadi."
            ) from exc
        stem = _safe_stem(file.filename or "upload")
    else:
        if (
            "/" in sample_clean
            or "\\" in sample_clean
            or ".." in sample_clean
            or Path(sample_clean).name != sample_clean
        ):
            raise HTTPException(status_code=400, detail=f"Gecersiz ornek adi: {sample_clean}")

        samples_root = SAMPLES_DIR.resolve()
        sample_path = (SAMPLES_DIR / sample_clean).resolve()
        if sample_path.parent != samples_root:
            raise HTTPException(status_code=400, detail="Gecersiz ornek yolu.")
        if not sample_path.is_file():
            raise HTTPException(
                status_code=404, detail=f"Ornek gorsel bulunamadi: {sample_clean}"
            )
        try:
            opened = Image.open(sample_path)
            transposed = ImageOps.exif_transpose(opened)
            pil_img = (transposed if transposed is not None else opened).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400, detail=f"Ornek gorsel okunamadi: {sample_clean}"
            ) from exc
        stem = _safe_stem(sample_path.name)
        source_image_url = f"/samples/{sample_clean}"

    if max(pil_img.size) > 1600:
        pil_img.thumbnail((1600, 1600), Image.Resampling.BILINEAR)

    img_w, img_h = pil_img.size

    def _run_predict() -> tuple[Any, float]:
        t_start = time.perf_counter()
        with torch.inference_mode():
            pred_results = model.predict(
                pil_img,
                conf=conf_clamped,
                iou=iou_clamped,
                imgsz=imgsz,
                classes=parsed_classes,
                device=DEVICE,
                half=CUDA_AVAILABLE,
                rect=False,
                verbose=False,
            )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return pred_results, elapsed_ms

    loop = asyncio.get_running_loop()
    results, inference_ms = await loop.run_in_executor(_INFERENCE_EXECUTOR, _run_predict)

    # Ultralytics plot() returns BGR numpy array; convert BGR -> RGB before PIL encoding.
    rgb_arr = results[0].plot()[..., ::-1]
    annotated_pil = Image.fromarray(rgb_arr)

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_name = f"pred_{int(time.time() * 1000)}_{stem}.jpg"
    out_path = PREDICTIONS_DIR / out_name

    buf = io.BytesIO()
    annotated_pil.save(buf, format="JPEG", quality=85)
    jpeg_bytes = buf.getvalue()
    out_path.write_bytes(jpeg_bytes)

    b64_encoded = base64.b64encode(jpeg_bytes).decode("ascii")
    data_uri = f"data:image/jpeg;base64,{b64_encoded}"

    model_names = getattr(model, "names", CLASS_NAMES) or CLASS_NAMES
    raw_detections: List[Dict[str, Any]] = []
    img_area = float(img_w * img_h) if img_w > 0 and img_h > 0 else 1.0

    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            conf_val = float(box.conf[0].item())
            cid = int(box.cls[0].item())
            cname = str(model_names.get(cid, CLASS_NAMES.get(cid, f"class_{cid}")))
            category = CLASS_TO_CATEGORY.get(cid, "personnel_weapons")

            x1, y1, x2, y2 = xyxy
            box_area = max(0.0, (x2 - x1) * (y2 - y1))
            area_pct = (box_area / img_area) * 100.0

            raw_detections.append(
                {
                    "class_id": cid,
                    "class_name": cname,
                    "category": category,
                    "confidence": round(conf_val, 4),
                    "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "bbox_norm": [
                        round(max(0.0, min(1.0, x1 / img_w)), 4),
                        round(max(0.0, min(1.0, y1 / img_h)), 4),
                        round(max(0.0, min(1.0, x2 / img_w)), 4),
                        round(max(0.0, min(1.0, y2 / img_h)), 4),
                    ],
                    "area_pct": round(area_pct, 2),
                }
            )

    raw_detections.sort(key=lambda d: d["confidence"], reverse=True)

    detections: List[Dict[str, Any]] = []
    class_counts: Dict[str, int] = {}
    threat_summary: Dict[str, int] = {
        "heavy_armor_artillery": 0,
        "air_naval": 0,
        "personnel_weapons": 0,
        "civilian": 0,
    }

    for idx, det in enumerate(raw_detections, start=1):
        detections.append({"id": idx, **det})
        cname = det["class_name"]
        class_counts[cname] = class_counts.get(cname, 0) + 1
        cat = det["category"]
        if cat in threat_summary:
            threat_summary[cat] += 1

    return {
        "image_width": img_w,
        "image_height": img_h,
        "inference_ms": round(inference_ms, 2),
        "model_used": model_name,
        "device_used": DEVICE_NAME,
        "annotated_image_url": f"/predictions/{out_name}",
        "annotated_image_b64": data_uri,
        "source_image_url": source_image_url,
        "total_detections": len(detections),
        "class_counts": class_counts,
        "threat_summary": threat_summary,
        "detections": detections,
    }


# Ensure mount directories exist prior to mounting static routes.
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
WEB_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/graphs", StaticFiles(directory=str(GRAPHS_DIR)), name="graphs")
app.mount("/predictions", StaticFiles(directory=str(PREDICTIONS_DIR)), name="predictions")
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SENTINEL FastAPI Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port number to bind")
    cli_args = parser.parse_args()
    uvicorn.run(app, host=cli_args.host, port=cli_args.port)
