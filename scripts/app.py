"""Streamlit tactical interface for Military Object Detection (YOLOv8)."""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
SAMPLES_DIR = ROOT_DIR / "data" / "test_images"
PREDICTIONS_DIR = ROOT_DIR / "results" / "predictions"

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif"}
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp", "bmp", "jfif"]

THREAT_CATEGORIES: Dict[str, set[int]] = {
    "heavy_armor_artillery": {2, 3, 4, 8},
    "air_naval": {10, 11},
    "personnel_weapons": {0, 1, 6, 9},
    "civilian": {5, 7},
}
CLASS_TO_CATEGORY: Dict[int, str] = {
    cid: cat for cat, cids in THREAT_CATEGORIES.items() for cid in cids
}
CATEGORY_LABELS: Dict[str, str] = {
    "heavy_armor_artillery": "Agir Zirhli & Topcu",
    "air_naval": "Hava & Deniz",
    "personnel_weapons": "Personel & Mevzi",
    "civilian": "Sivil",
}


def _warmup_model(model: YOLO, device: Any, use_half: bool) -> None:
    """Fuse layers and run dummy + optional sample warmup passes."""
    model.fuse()
    warmup_sample = SAMPLES_DIR / "dvids_image_8041648.jpg"
    with torch.inference_mode():
        model.predict(
            np.zeros((640, 640, 3), dtype=np.uint8),
            imgsz=640,
            device=device,
            half=use_half,
            rect=False,
            verbose=False,
        )
        if warmup_sample.is_file():
            with Image.open(warmup_sample) as sample_img:
                model.predict(
                    sample_img.convert("RGB"),
                    imgsz=640,
                    device=device,
                    half=use_half,
                    rect=False,
                    verbose=False,
                )


@st.cache_resource
def load_yolo_model(model_path_str: str) -> YOLO:
    """Load, fuse, warm up, and cache a YOLOv8 model across Streamlit reruns."""
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.backends.cudnn.benchmark = True
        model = YOLO(model_path_str)
        try:
            _warmup_model(model, device=0, use_half=True)
            setattr(model, "_sentinel_device", 0)
            setattr(model, "_sentinel_half", True)
            return model
        except (torch.OutOfMemoryError, RuntimeError):
            del model
            torch.cuda.empty_cache()

    model = YOLO(model_path_str)
    _warmup_model(model, device="cpu", use_half=False)
    setattr(model, "_sentinel_device", "cpu")
    setattr(model, "_sentinel_half", False)
    return model


def list_model_options() -> List[str]:
    """Return available weight filenames prioritizing best.pt and last.pt."""
    preferred = ["best.pt", "last.pt"]
    available = [name for name in preferred if (MODELS_DIR / name).is_file()]
    if not available and MODELS_DIR.is_dir():
        available = sorted(p.name for p in MODELS_DIR.glob("*.pt") if p.is_file())
    return available or ["best.pt"]


def list_sample_images() -> List[Path]:
    """Return sorted sample image paths from data/test_images/."""
    if not SAMPLES_DIR.is_dir():
        return []
    return sorted(
        (
            p
            for p in SAMPLES_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
        ),
        key=lambda p: p.name.lower(),
    )


def _safe_stem(name: str) -> str:
    """Sanitize filename stem for saved prediction output."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._-")
    return cleaned or "capture"


def _decode_and_normalize_image(raw_bytes: bytes) -> Image.Image:
    """Decode bytes, apply EXIF orientation, convert to RGB, and cap at 1600 px."""
    opened = Image.open(io.BytesIO(raw_bytes))
    transposed = ImageOps.exif_transpose(opened)
    pil_img = (transposed if transposed is not None else opened).convert("RGB")
    if max(pil_img.size) > 1600:
        pil_img.thumbnail((1600, 1600), Image.Resampling.BILINEAR)
    return pil_img


def _render_detections_html(detections: List[Dict[str, Any]]) -> str:
    """Render detection breakdown as a clean dark-styled pure HTML table."""
    rows_html: List[str] = []
    for det in detections:
        cname = html.escape(str(det["class_name"]))
        cat_key = str(det["category"])
        cat_label = html.escape(CATEGORY_LABELS.get(cat_key, cat_key))
        conf_pct = f"{det['confidence'] * 100:.1f}%"
        bbox_str = html.escape(", ".join(f"{v:.1f}" for v in det["bbox_xyxy"]))
        rows_html.append(
            "<tr>"
            f"<td>#{int(det['id'])}</td>"
            f"<td><strong>{cname}</strong></td>"
            f"<td>{cat_label}</td>"
            f"<td class=\"num\">{conf_pct}</td>"
            f"<td class=\"mono\">[{bbox_str}]</td>"
            f"<td class=\"num\">{det['area_pct']:.2f}%</td>"
            "</tr>"
        )

    return (
        "<style>"
        ".sentinel-tbl-wrap { width: 100%; overflow-x: auto; border: 1px solid #24303D; "
        "border-radius: 8px; background: #121920; }"
        ".sentinel-tbl { width: 100%; border-collapse: collapse; font-size: 0.9rem; color: #EDEBE6; }"
        ".sentinel-tbl th { text-align: left; padding: 10px 12px; background: #17212B; "
        "color: #D4A853; font-weight: 600; border-bottom: 1px solid #24303D; }"
        ".sentinel-tbl td { padding: 8px 12px; border-bottom: 1px solid #1C2631; }"
        ".sentinel-tbl tr:last-child td { border-bottom: none; }"
        ".sentinel-tbl tr:hover td { background: #18222C; }"
        ".sentinel-tbl .num { text-align: right; font-variant-numeric: tabular-nums; }"
        ".sentinel-tbl .mono { font-family: monospace; font-size: 0.82rem; color: #B9C2CC; }"
        "</style>"
        "<div class=\"sentinel-tbl-wrap\">"
        "<table class=\"sentinel-tbl\">"
        "<thead><tr>"
        "<th>ID</th><th>Sinif</th><th>Kategori</th>"
        "<th style=\"text-align:right;\">Guven</th><th>BBox (xyxy)</th>"
        "<th style=\"text-align:right;\">Alan %</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
        "</div>"
    )


def main() -> None:
    """Render the Streamlit Military Object Detection dashboard."""
    st.set_page_config(
        page_title="SENTINEL — Military Object Detection (YOLOv8)",
        layout="wide",
    )

    st.markdown(
        "<div style=\"padding: 12px 16px; margin-bottom: 14px; border-radius: 8px; "
        "border: 1px solid #D4A853; background: #121920; color: #EDEBE6; "
        "display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;\">"
        "<span><strong style=\"color:#D4A853;\">SENTINEL Taktik Web Konsolu</strong> — "
        "Tam HUD gorunumu, coklu sinif filtresi ve egitim telemetrisi icin ana web konsoluna gecin.</span>"
        "<a href=\"http://127.0.0.1:8000\" target=\"_blank\" "
        "style=\"padding: 6px 12px; border-radius: 6px; background: #D4A853; color: #0B1014; "
        "font-weight: 600; text-decoration: none;\">Konsolu Ac (127.0.0.1:8000)</a>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.title("Military Object Detection (YOLOv8)")

    cuda_available = torch.cuda.is_available()
    device: Any = 0 if cuda_available else "cpu"
    device_label = torch.cuda.get_device_name(0) if cuda_available else "CPU"

    with st.sidebar:
        st.header("Inference Controls")
        st.caption(f"Compute Device: {device_label}")

        model_options = list_model_options()
        selected_model = st.selectbox("Model Weights", model_options, index=0)

        conf_thresh = st.slider(
            "Confidence Threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05
        )
        iou_thresh = st.slider(
            "IoU NMS Threshold", min_value=0.10, max_value=0.95, value=0.45, step=0.05
        )
        imgsz = st.selectbox("Image Size (px)", [320, 480, 640, 960, 1280], index=2)

        st.divider()
        sample_files = list_sample_images()
        sample_labels = ["(None — use uploaded file)"] + [p.name for p in sample_files]
        selected_sample = st.selectbox("Sample Reconnaissance Image", sample_labels, index=0)

    # Pre-warm the selected model immediately on page load.
    model_path = MODELS_DIR / selected_model
    if not model_path.is_file():
        st.error(f"Model file not found: {model_path}")
        return
    model = load_yolo_model(str(model_path))
    active_device: Any = getattr(model, "_sentinel_device", device)
    use_half: bool = bool(getattr(model, "_sentinel_half", active_device != "cpu"))
    if cuda_available and active_device == "cpu":
        st.sidebar.caption("Active Fallback: CPU (CUDA commit memory limited)")

    uploaded_file = st.file_uploader(
        "Upload a reconnaissance image (JPG / PNG / WEBP / BMP / JFIF)",
        type=UPLOAD_TYPES,
    )

    raw_bytes: bytes | None = None
    source_stem = "capture"
    source_caption = "Input Image"

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        source_stem = _safe_stem(uploaded_file.name)
        source_caption = f"Uploaded: {uploaded_file.name}"
    elif selected_sample != sample_labels[0]:
        sample_path = SAMPLES_DIR / selected_sample
        if sample_path.is_file():
            raw_bytes = sample_path.read_bytes()
            source_stem = _safe_stem(sample_path.name)
            source_caption = f"Sample: {sample_path.name}"

    if raw_bytes is None:
        st.info("Upload an image or select a sample image from the sidebar to run detection.")
        return

    try:
        image = _decode_and_normalize_image(raw_bytes)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"Failed to decode image: {exc}")
        return

    img_sha1 = hashlib.sha1(raw_bytes).hexdigest()
    cache_key = (img_sha1, selected_model, conf_thresh, iou_thresh, imgsz)

    col_src, col_res = st.columns(2)
    with col_src:
        st.image(image, caption=source_caption, width="stretch")

    reanalyze_clicked = st.button("Yeniden Analiz Et", type="primary")
    needs_run = st.session_state.get("last_detect_key") != cache_key or reanalyze_clicked

    if needs_run:
        with st.spinner("Running YOLOv8 detection..."):
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    results = model.predict(
                        image,
                        conf=conf_thresh,
                        iou=iou_thresh,
                        imgsz=imgsz,
                        device=active_device,
                        half=use_half,
                        rect=False,
                        verbose=False,
                    )
            except (torch.OutOfMemoryError, RuntimeError):
                if active_device == "cpu":
                    raise
                torch.cuda.empty_cache()
                active_device = "cpu"
                use_half = False
                setattr(model, "_sentinel_device", "cpu")
                setattr(model, "_sentinel_half", False)
                model.to("cpu")
                with torch.inference_mode():
                    results = model.predict(
                        image,
                        conf=conf_thresh,
                        iou=iou_thresh,
                        imgsz=imgsz,
                        device="cpu",
                        half=False,
                        rect=False,
                        verbose=False,
                    )
            inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            # Convert Ultralytics BGR output to RGB.
            result_rgb = results[0].plot()[..., ::-1]
            annotated_pil = Image.fromarray(result_rgb)

            PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
            out_name = f"pred_{int(time.time() * 1000)}_{source_stem}.jpg"
            output_path = PREDICTIONS_DIR / out_name

            img_buf = io.BytesIO()
            annotated_pil.save(img_buf, format="JPEG", quality=85)
            jpeg_bytes = img_buf.getvalue()
            output_path.write_bytes(jpeg_bytes)

            img_w, img_h = image.size
            img_area = float(img_w * img_h) if img_w > 0 and img_h > 0 else 1.0
            model_names = getattr(model, "names", {}) or {}
            detections: List[Dict[str, Any]] = []

            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for idx, box in enumerate(boxes, start=1):
                    xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                    conf_val = round(float(box.conf[0].item()), 4)
                    cid = int(box.cls[0].item())
                    cname = str(model_names.get(cid, f"class_{cid}"))
                    area_pct = round(
                        max(0.0, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])) / img_area * 100.0,
                        2,
                    )
                    detections.append(
                        {
                            "id": idx,
                            "class_id": cid,
                            "class_name": cname,
                            "category": CLASS_TO_CATEGORY.get(cid, "personnel_weapons"),
                            "confidence": conf_val,
                            "bbox_xyxy": xyxy,
                            "area_pct": area_pct,
                        }
                    )

            detections.sort(key=lambda d: d["confidence"], reverse=True)
            for idx, det in enumerate(detections, start=1):
                det["id"] = idx

            st.session_state["last_detect_key"] = cache_key
            st.session_state["last_detect_result"] = {
                "annotated_pil": annotated_pil,
                "jpeg_bytes": jpeg_bytes,
                "out_name": out_name,
                "inference_ms": inference_ms,
                "img_w": img_w,
                "img_h": img_h,
                "detections": detections,
            }

    cached = st.session_state["last_detect_result"]
    annotated_pil = cached["annotated_pil"]
    jpeg_bytes = cached["jpeg_bytes"]
    out_name = cached["out_name"]
    inference_ms = cached["inference_ms"]
    img_w = cached["img_w"]
    img_h = cached["img_h"]
    detections = cached["detections"]

    with col_res:
        st.image(
            annotated_pil,
            caption=f"Detection Result ({inference_ms} ms | {selected_model})",
            width="stretch",
        )

    st.subheader(f"Detection Breakdown ({len(detections)} targets)")
    if detections:
        st.markdown(_render_detections_html(detections), unsafe_allow_html=True)
    else:
        st.warning("No objects detected above the current confidence threshold.")

    report_payload = {
        "source": source_caption,
        "image_width": img_w,
        "image_height": img_h,
        "model_used": selected_model,
        "device": device_label,
        "conf": conf_thresh,
        "iou": iou_thresh,
        "imgsz": imgsz,
        "inference_ms": inference_ms,
        "total_detections": len(detections),
        "detections": detections,
    }

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            "Download Annotated Image (JPG)",
            data=jpeg_bytes,
            file_name=out_name,
            mime="image/jpeg",
        )
    with dl_col2:
        st.download_button(
            "Download Detection Report (JSON)",
            data=json.dumps(report_payload, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name=f"report_{source_stem}.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
