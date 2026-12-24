"""End-to-end verification test suite for the Military Object Detection (SENTINEL) project."""

from __future__ import annotations

import ast
import base64
import importlib.util
import io
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML_PATH = PROJECT_ROOT / "data" / "data.yaml"
TEST_IMAGES_DIR = PROJECT_ROOT / "data" / "test_images"
BEST_MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SERVER_PATH = SCRIPTS_DIR / "server.py"
APP_PATH = SCRIPTS_DIR / "app.py"
STREAMLIT_CONFIG_PATH = PROJECT_ROOT / ".streamlit" / "config.toml"

EXPECTED_CLASSES: dict[int, str] = {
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

BANNED_EMOJIS = ("🚀", "🔍", "📤", "📥", "✨")


def _load_server_module():
    """Load scripts/server.py cleanly regardless of current working directory."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location("sentinel_server", SERVER_PATH)
    assert spec is not None and spec.loader is not None, f"Cannot load {SERVER_PATH}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _decode_b64_image(b64_str: str) -> Image.Image:
    """Decode a base64 string or data URI into a PIL RGB Image."""
    if "," in b64_str and b64_str.startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img.convert("RGB")


@pytest.fixture(scope="module")
def api_client() -> TestClient:
    """Provide a FastAPI TestClient wired to scripts/server.py."""
    server_mod = _load_server_module()
    return TestClient(server_mod.app)


# ---------------------------------------------------------------------------
# 1. Model & Class Integrity
# ---------------------------------------------------------------------------


def test_best_model_loads_with_12_military_classes() -> None:
    """Verify models/best.pt loads cleanly and exposes the exact 12 military classes."""
    assert BEST_MODEL_PATH.is_file(), f"Missing model weights at {BEST_MODEL_PATH}"
    model = YOLO(str(BEST_MODEL_PATH))
    names = {int(k): str(v) for k, v in model.names.items()}
    assert len(names) == 12
    assert names == EXPECTED_CLASSES


# ---------------------------------------------------------------------------
# 2. Data Configuration & Test Images
# ---------------------------------------------------------------------------


def test_data_yaml_valid_and_portable() -> None:
    """Verify data/data.yaml is valid YAML, has nc==12, and no hardcoded Windows paths."""
    assert DATA_YAML_PATH.is_file(), f"Missing {DATA_YAML_PATH}"
    raw_text = DATA_YAML_PATH.read_text(encoding="utf-8")
    assert "c:\\military_object_detection" not in raw_text.lower()
    assert "c:/military_object_detection" not in raw_text.lower()

    parsed = yaml.safe_load(raw_text)
    assert isinstance(parsed, dict)
    assert parsed.get("nc") == 12

    names = parsed.get("names")
    assert isinstance(names, dict)
    assert {int(k): str(v) for k, v in names.items()} == EXPECTED_CLASSES

    for split_key in ("train", "val", "test"):
        split_val = str(parsed.get(split_key, ""))
        assert split_val, f"Missing '{split_key}' in data.yaml"
        assert not Path(split_val).is_absolute(), (
            f"data.yaml '{split_key}' must be relative, got: {split_val}"
        )


def test_images_directory_has_at_least_five_valid_jpgs() -> None:
    """Verify data/test_images/ contains at least 5 valid .jpg images."""
    assert TEST_IMAGES_DIR.is_dir(), f"Missing directory {TEST_IMAGES_DIR}"
    jpg_files = sorted(
        p for p in TEST_IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    )
    assert len(jpg_files) >= 5, f"Expected >= 5 JPG images, found {len(jpg_files)}"

    for img_path in jpg_files:
        with Image.open(img_path) as img:
            img.verify()
        with Image.open(img_path) as img:
            w, h = img.size
            assert w > 0 and h > 0, f"Invalid image dimensions for {img_path}"


# ---------------------------------------------------------------------------
# 3. CLI Scripts Subprocess & CWD-Independence Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("script_name", ["detect.py", "val.py", "train.py", "export.py"])
def test_cli_scripts_help_succeeds(script_name: str, tmp_path: Path) -> None:
    """Verify --help returns exit code 0 for all CLI scripts even from another CWD."""
    script_path = SCRIPTS_DIR / script_name
    assert script_path.is_file(), f"Missing script {script_path}"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert proc.returncode == 0, f"{script_name} --help failed:\n{proc.stderr}\n{proc.stdout}"
    assert "usage" in proc.stdout.lower()


def test_detect_cli_cwd_independent(tmp_path: Path) -> None:
    """Verify detect.py runs cleanly from an arbitrary CWD and writes predictions to --save-dir."""
    sample_img = TEST_IMAGES_DIR / "dvids_image_8041648.jpg"
    if not sample_img.is_file():
        jpgs = sorted(TEST_IMAGES_DIR.glob("*.jpg"))
        assert jpgs, "No sample JPGs available in data/test_images"
        sample_img = jpgs[0]

    save_dir = tmp_path / "cli_preds"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "detect.py"),
            "--source",
            str(sample_img),
            "--save-dir",
            str(save_dir),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert proc.returncode == 0, f"detect.py failed:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    saved_outputs = list(save_dir.rglob("*.jpg")) + list(save_dir.rglob("*.png"))
    assert saved_outputs, f"Expected annotated prediction output under {save_dir}"


def test_detect_cli_nonexistent_source_fails_gracefully(tmp_path: Path) -> None:
    """Verify detect.py exits non-zero cleanly when given a nonexistent --source."""
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "detect.py"),
            "--source",
            str(tmp_path / "nonexistent.jpg"),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert proc.returncode != 0
    combined_output = f"{proc.stdout}\n{proc.stderr}".strip()
    assert combined_output, "Expected an informative error message on missing source"


# ---------------------------------------------------------------------------
# 4. FastAPI Server & Security / Regression Tests
# ---------------------------------------------------------------------------


def test_root_serves_sentinel_html_without_emojis(api_client: TestClient) -> None:
    """GET / returns 200 with SENTINEL HTML and zero banned emoji icons."""
    resp = api_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "").lower()
    html = resp.text
    assert "SENTINEL" in html
    for emoji in BANNED_EMOJIS:
        assert emoji not in html, f"Banned emoji {emoji!r} found in index HTML"


def test_api_health(api_client: TestClient) -> None:
    """GET /api/health returns status ok, 12 classes, and best.pt in available_models."""
    resp = api_client.get("/api/health")
    assert resp.status_code == 200
    data: dict[str, Any] = resp.json()
    assert data["status"] == "ok"
    assert isinstance(data["classes"], dict)
    assert len(data["classes"]) == 12
    assert {int(k): v for k, v in data["classes"].items()} == EXPECTED_CLASSES

    model_names = [
        m["name"] if isinstance(m, dict) else m for m in data["available_models"]
    ]
    assert "best.pt" in model_names


def test_api_samples(api_client: TestClient) -> None:
    """GET /api/samples returns at least 5 sample reconnaissance images."""
    resp = api_client.get("/api/samples")
    assert resp.status_code == 200
    data = resp.json()
    samples = data.get("samples", [])
    assert len(samples) >= 5
    for item in samples:
        assert "filename" in item and "url" in item


def test_api_metrics(api_client: TestClient) -> None:
    """GET /api/metrics returns multi-epoch training metrics, best_map50 > 0.5, and graphs."""
    resp = api_client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.json()

    summary = data.get("summary", data)
    assert summary["total_epochs"] >= 10
    assert summary["best_map50"] > 0.5

    history = data.get("history", [])
    assert len(history) == summary["total_epochs"]

    graphs = data.get("graphs", [])
    assert len(graphs) > 0


def test_api_detect_sample_image(api_client: TestClient) -> None:
    """POST /api/detect on dvids_image_8041648.jpg returns valid detections and annotated image."""
    resp = api_client.post(
        "/api/detect",
        data={"sample_name": "dvids_image_8041648.jpg", "conf": "0.25", "iou": "0.45"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert data["total_detections"] >= 1
    assert isinstance(data["detections"], list)
    assert len(data["detections"]) == data["total_detections"]
    assert data["annotated_image_b64"]

    decoded_img = _decode_b64_image(data["annotated_image_b64"])
    assert decoded_img.size == (data["image_width"], data["image_height"])

    for det in data["detections"]:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        nx1, ny1, nx2, ny2 = det["bbox_norm"]
        assert x2 > x1 and y2 > y1
        assert 0.0 <= nx1 < nx2 <= 1.0
        assert 0.0 <= ny1 < ny2 <= 1.0
        assert 0.0 < det["confidence"] <= 1.0


def test_api_detect_bgr_to_rgb_channel_order_regression(api_client: TestClient) -> None:
    """Deterministic BGR->RGB regression test using an in-memory pure red (255, 0, 0) image."""
    red_img = Image.new("RGB", (320, 320), color=(255, 0, 0))
    buf = io.BytesIO()
    red_img.save(buf, format="PNG")
    buf.seek(0)

    resp = api_client.post(
        "/api/detect",
        files={"file": ("pure_red.png", buf, "image/png")},
        data={"conf": "0.25", "iou": "0.45", "imgsz": "320"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()

    out_img = _decode_b64_image(data["annotated_image_b64"])
    r, g, b = out_img.getpixel((5, 5))
    assert r > 200 and b < 50, (
        f"BGR->RGB channel inversion suspected at pixel (5,5): got R={r}, G={g}, B={b}"
    )


def test_api_detect_security_and_validation(api_client: TestClient) -> None:
    """Verify path traversal attempts, corrupt image bytes, and missing inputs return HTTP 400."""
    # Path traversal in model_name
    resp_model = api_client.post(
        "/api/detect",
        data={"sample_name": "dvids_image_8041648.jpg", "model_name": "../secret.pt"},
    )
    assert resp_model.status_code == 400

    # Path traversal in sample_name
    resp_sample = api_client.post(
        "/api/detect",
        data={"sample_name": "../data.yaml"},
    )
    assert resp_sample.status_code == 400

    # Corrupt image bytes
    resp_corrupt = api_client.post(
        "/api/detect",
        files={"file": ("corrupt.jpg", b"not-a-valid-jpeg-payload", "image/jpeg")},
    )
    assert resp_corrupt.status_code == 400

    # Missing both file and sample_name
    resp_missing = api_client.post("/api/detect", data={"conf": "0.25"})
    assert resp_missing.status_code == 400


def test_api_detect_high_res_upload_downscale_and_speed(api_client: TestClient) -> None:
    """Upload 3000x2000 JPEG and .webp to POST /api/detect; verify <=1600 downscale and <250ms warm inference."""
    # Ensure model is warm even when this test runs in isolation via -k
    warmup_resp = api_client.post(
        "/api/detect",
        data={"sample_name": "dvids_image_8041648.jpg", "conf": "0.25", "iou": "0.45"},
    )
    assert warmup_resp.status_code == 200, warmup_resp.text

    # 1. In-memory 3000x2000 RGB JPEG upload
    hi_res_jpg = Image.new("RGB", (3000, 2000), color=(48, 72, 54))
    jpg_buf = io.BytesIO()
    hi_res_jpg.save(jpg_buf, format="JPEG", quality=92)
    jpg_buf.seek(0)

    resp_jpg = api_client.post(
        "/api/detect",
        files={"file": ("recon_3000x2000.jpg", jpg_buf, "image/jpeg")},
        data={"conf": "0.25", "iou": "0.45", "imgsz": "640"},
    )
    assert resp_jpg.status_code == 200, resp_jpg.text
    jpg_data = resp_jpg.json()
    assert jpg_data["image_width"] <= 1600
    assert jpg_data["image_height"] <= 1600
    jpg_ms = float(jpg_data["inference_ms"])
    print(f"[perf] 3000x2000 JPEG warm inference_ms={jpg_ms:.2f}")
    assert jpg_ms < 250.0, f"Expected warm JPEG inference_ms < 250, got {jpg_ms:.2f} ms"

    # 2. In-memory .webp image upload
    hi_res_webp = Image.new("RGB", (2400, 1600), color=(64, 80, 68))
    webp_buf = io.BytesIO()
    hi_res_webp.save(webp_buf, format="WEBP", quality=90)
    webp_buf.seek(0)

    resp_webp = api_client.post(
        "/api/detect",
        files={"file": ("recon_sample.webp", webp_buf, "image/webp")},
        data={"conf": "0.25", "iou": "0.45", "imgsz": "640"},
    )
    assert resp_webp.status_code == 200, resp_webp.text
    webp_data = resp_webp.json()
    assert webp_data["image_width"] <= 1600
    assert webp_data["image_height"] <= 1600
    webp_ms = float(webp_data["inference_ms"])
    print(f"[perf] 2400x1600 WEBP warm inference_ms={webp_ms:.2f}")
    assert webp_ms < 250.0, f"Expected warm WEBP inference_ms < 250, got {webp_ms:.2f} ms"


# ---------------------------------------------------------------------------
# 5. Streamlit app.py AST & Sanity Checks
# ---------------------------------------------------------------------------


def test_streamlit_app_ast_and_rgb_fix() -> None:
    """Verify scripts/app.py parses cleanly, uses @st.cache_resource, and converts BGR->RGB."""
    assert APP_PATH.is_file(), f"Missing {APP_PATH}"
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    has_cache_resource = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "cache_resource" in dec_src:
                    has_cache_resource = True

    assert has_cache_resource, "scripts/app.py must use @st.cache_resource for model loading"
    assert "::-1" in source or "COLOR_BGR2RGB" in source, (
        "scripts/app.py must convert YOLO BGR plot output to RGB via ::-1 or COLOR_BGR2RGB"
    )


def test_streamlit_crash_prevention_and_config() -> None:
    """Verify scripts/app.py avoids st.dataframe/use_container_width and .streamlit/config.toml disables file watcher."""
    assert APP_PATH.is_file(), f"Missing {APP_PATH}"
    source = APP_PATH.read_text(encoding="utf-8")

    assert "st.dataframe" not in source, "scripts/app.py must not call st.dataframe"
    assert "use_container_width" not in source, (
        "scripts/app.py must not use deprecated use_container_width"
    )

    assert STREAMLIT_CONFIG_PATH.is_file(), f"Missing {STREAMLIT_CONFIG_PATH}"
    config_text = STREAMLIT_CONFIG_PATH.read_text(encoding="utf-8")
    parsed_cfg = tomllib.loads(config_text)
    assert parsed_cfg.get("server", {}).get("fileWatcherType") == "none", (
        ".streamlit/config.toml must set [server] fileWatcherType = \"none\""
    )
