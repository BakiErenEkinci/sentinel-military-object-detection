# SENTINEL — Military Object Detection (YOLO11m)
<img width="1611" height="803" alt="image" src="https://github.com/user-attachments/assets/cbbb6a5a-6dc2-4d59-a511-0651b69c1d35" />

Custom-trained **YOLO11m** (`C3k2` + `C2PSA`) object detection system for identifying **12 military and civilian asset classes** across aerial, satellite, and ground reconnaissance imagery. Includes the **SENTINEL** FastAPI Tactical Web Console, a Streamlit interactive app, a leak-free stratified dataset preparation pipeline, portable CLI scripts, and a 19-test `pytest` verification suite.

## Key Results (`models/best.pt` — YOLO11m, 36 Epochs)

Evaluated on a deduplicated, **zero-leakage stratified split** (`23,860` unique images; `20,681` train with rare-class oversampling / `2,862` val / `1,431` test):

| Metric | Previous YOLOv8m (`val`) | **YOLO11m (`val`)** | Gain | **YOLO11m (`test`)** |
|---|---:|---:|---:|---:|
| **mAP@50** | `69.06%` | **`74.83%`** *(Ep. 29)* | **`+5.77%`** | `67.15%` |
| **mAP@50-95** | `52.29%` | **`53.92%`** | **`+1.62%`** | `49.25%` |
| **Precision** | `71.45%` | **`76.21%`** *(peak `80.65%`)* | **`+4.76%`** | **`78.92%`** |
| **Recall** | `65.77%` | **`73.05%`** *(peak `75.27%`)* | **`+7.28%`** | `61.95%` |

### Per-Class Validation AP@50

| Class | YOLOv8m Baseline | **YOLO11m (`best.pt`)** | Delta |
|---|---:|---:|---:|
| `camouflage_soldier` | 0.9186 | **0.9300** | +0.0114 |
| `military_aircraft` | 0.9262 | **0.9203** | -0.0059 |
| `military_tank` | 0.9192 | **0.9149** | -0.0043 |
| `military_warship` | 0.8647 | **0.9035** | **+0.0388** |
| `weapon` | 0.8088 | **0.8661** | **+0.0573** |
| `military_truck` | 0.8076 | **0.8583** | **+0.0507** |
| `civilian_vehicle` | 0.7427 | **0.8487** | **+0.1060** |
| `soldier` | 0.7122 | **0.7283** | **+0.0162** |
| `military_artillery` | 0.6035 | **0.7057** | **+0.1022** |
| `military_vehicle` | 0.6651 | **0.6274** | -0.0377 |
| `civilian` | 0.3187 | **0.3894** | **+0.0708** |
| `trench` | 0.0000 | **0.2871** | **+0.2871** |

Full JSON reports are available in `results/final_metrics.json` and `results/baseline_metrics.json`.

## Project Structure

```text
sentinel-military-object-detection/
├── BASLAT_ARAYUZ.bat            # Windows one-click launcher for SENTINEL Web UI
├── data/
│   ├── data.yaml                # Portable 12-class YOLO dataset config
│   └── test_images/             # 10 verified multi-class sample recon images
├── models/
│   └── best.pt                  # Trained YOLO11m weights (38.6 MB, 12 classes)
├── results/
│   ├── metrics.csv              # 36-epoch training & validation telemetry
│   ├── final_metrics.json       # Final val & test per-class AP@50 report
│   ├── baseline_metrics.json    # Previous YOLOv8m baseline report
│   └── graphs/                  # Training curves, PR/F1 curves, confusion matrices
├── scripts/
│   ├── server.py                # FastAPI CUDA/FP16 inference server + static UI
│   ├── app.py                   # Streamlit interactive dashboard
│   ├── prepare_dataset.py       # SHA-256 deduplication & stratified split builder
│   ├── train.py                 # CLI training script with resume & auto-deploy
│   ├── detect.py                # CLI inference script
│   ├── val.py                   # CLI validation script
│   └── export.py                # CLI model export script (ONNX, TorchScript, etc.)
├── web/
│   ├── index.html               # SENTINEL Tactical Recon Console UI
│   ├── styles.css               # Obsidian Slate + Tactical Amber dark theme
│   └── app.js                   # Interactive HUD canvas, upload pipeline & telemetry
├── tests/
│   └── test_project.py          # 19 automated model, CLI, API & UI tests
├── .streamlit/config.toml       # Streamlit dark theme & stability config
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch SENTINEL Web Console (FastAPI — Recommended)

```bash
python scripts/server.py --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser (or double-click `BASLAT_ARAYUZ.bat` on Windows).

- CUDA FP16 inference with fused Conv+BN layers and real-sample NMS warmup (`~50 ms` per image on RTX 4060)
- 3-mode viewport (Vector HUD Canvas, YOLO Annotated Output, Raw Recon Image)
- Interactive 36-epoch dual-axis telemetry chart (`GET /api/metrics`)

### 3. Launch Streamlit UI (Alternative)

```bash
streamlit run scripts/app.py
```


## CLI Usage

```bash
# Single image inference
python scripts/detect.py --source data/test_images/dvids_image_8041648.jpg

# Prepare clean, leak-free stratified dataset from Kaggle archive
python scripts/prepare_dataset.py --source /path/to/military_object_dataset

# Train / resume YOLO11m
python scripts/train.py --weights models/yolo11m.pt --data data/data.yaml --epochs 36 --batch 4 --nbs 64

# Validate weights
python scripts/val.py --weights models/best.pt --data data/data.yaml --split val

# Export to ONNX
python scripts/export.py --weights models/best.pt --format onnx --imgsz 640
```

## Verification

```bash
python -m pytest tests/test_project.py -v
```

All **19/19** tests pass (model 12-class integrity, CLI CWD independence, BGR→RGB channel order regression, FastAPI security & high-res upload speed, and Streamlit stability checks).
