"""GPU-offloaded training pipeline using batched CUDA nvJPEG decode and tensor augmentations.

Moves JPEG decoding (torchvision.io.decode_jpeg on CUDA), aspect-preserving letterbox resize,
horizontal flip, scale+translate affine transform, HSV jitter, and random erasing off the CPU
onto the NVIDIA GPU, eliminating the single-threaded OpenCV CPU bottleneck under workers=0.

Validation and test splits remain on the standard Ultralytics OpenCV letterbox pipeline so
reported mAP metrics are strictly comparable to previous epochs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
import torchvision.io as tvio
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import torch_distributed_zero_first, unwrap_model

PAD_VALUE = 114.0 / 255.0


def is_cuda_nvjpeg_available() -> bool:
    """Return True if CUDA and torchvision nvJPEG decode API are available."""
    return torch.cuda.is_available() and hasattr(tvio, "decode_jpeg") and hasattr(tvio, "read_file")


def _decode_single_fallback(raw_bytes: torch.Tensor, im_file: str, device: torch.device) -> torch.Tensor:
    """Safe fallback decoding for rare non-standard JPEGs that nvJPEG rejects."""
    try:
        return tvio.decode_jpeg(raw_bytes, mode=tvio.ImageReadMode.RGB, device="cpu").to(device, non_blocking=True)
    except Exception:
        with Image.open(im_file) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            arr = np.asarray(pil_img, dtype=np.uint8)
        return torch.from_numpy(arr.copy()).permute(2, 0, 1).to(device, non_blocking=True)


def rgb_to_hsv_and_jitter(imgs: torch.Tensor, h_gain: float, s_gain: float, v_gain: float) -> torch.Tensor:
    """Vectorized in-place-safe HSV jitter on CUDA float32 RGB tensor (B, 3, H, W) in [0, 1]."""
    if h_gain <= 0.0 and s_gain <= 0.0 and v_gain <= 0.0:
        return imgs

    bsz = imgs.shape[0]
    device = imgs.device
    dtype = imgs.dtype

    # Per-image random gains matching Ultralytics semantics
    dh = (torch.empty(bsz, 1, 1, device=device, dtype=dtype).uniform_(-1.0, 1.0)) * h_gain
    gs = (torch.empty(bsz, 1, 1, device=device, dtype=dtype).uniform_(-1.0, 1.0)) * s_gain + 1.0
    gv = (torch.empty(bsz, 1, 1, device=device, dtype=dtype).uniform_(-1.0, 1.0)) * v_gain + 1.0

    r, g, b = imgs[:, 0], imgs[:, 1], imgs[:, 2]
    maxc = torch.maximum(torch.maximum(r, g), b)
    minc = torch.minimum(torch.minimum(r, g), b)
    delta = maxc - minc

    # Hue in [0, 1)
    h = torch.zeros_like(maxc)
    mask = delta > 1e-6
    inv_d = torch.where(mask, 1.0 / torch.clamp(delta, min=1e-6), torch.zeros_like(delta))
    mr = mask & (maxc == r)
    mg = mask & (maxc == g) & (~mr)
    mb = mask & (~mr) & (~mg)
    h = torch.where(mr, ((g - b) * inv_d) % 6.0, h)
    h = torch.where(mg, ((b - r) * inv_d) + 2.0, h)
    h = torch.where(mb, ((r - g) * inv_d) + 4.0, h)
    h = (h / 6.0 + dh) % 1.0

    # Saturation & Value
    s = torch.where(maxc > 1e-6, delta / torch.clamp(maxc, min=1e-6), torch.zeros_like(maxc))
    s = (s * gs).clamp_(0.0, 1.0)
    v = (maxc * gv).clamp_(0.0, 1.0)

    # HSV -> RGB
    h6 = h * 6.0
    hi = torch.floor(h6).to(torch.int64) % 6
    f = h6 - torch.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    out_r = torch.empty_like(v)
    out_g = torch.empty_like(v)
    out_b = torch.empty_like(v)

    m0 = hi == 0
    m1 = hi == 1
    m2 = hi == 2
    m3 = hi == 3
    m4 = hi == 4
    m5 = hi == 5

    out_r = torch.where(m0 | m5, v, torch.where(m1, q, torch.where(m2 | m3, p, t)))
    out_g = torch.where(m0, t, torch.where(m1 | m2, v, torch.where(m3, q, p)))
    out_b = torch.where(m0 | m1, p, torch.where(m2, t, torch.where(m3 | m4, v, q)))

    return torch.stack((out_r, out_g, out_b), dim=1)


def gpu_letterbox_and_augment(
    decoded_imgs: list[torch.Tensor],
    cls: torch.Tensor,
    bboxes: torch.Tensor,
    batch_idx: torch.Tensor,
    imgsz: int,
    fliplr: float = 0.5,
    scale_mag: float = 0.5,
    translate_mag: float = 0.1,
    hsv_h: float = 0.015,
    hsv_s: float = 0.6,
    hsv_v: float = 0.4,
    erasing: float = 0.1,
    augment: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perform letterbox resize and YOLO augmentations entirely on GPU.

    Args:
        decoded_imgs: List of B uint8 (3, H_i, W_i) RGB tensors on CUDA.
        cls: (N, 1) class tensor on CUDA.
        bboxes: (N, 4) normalized xywh boxes in each original image, on CUDA.
        batch_idx: (N,) float image indices in [0, B-1], on CUDA.
        imgsz: Square output canvas dimension (e.g. 640).

    Returns:
        (imgs, cls, bboxes, batch_idx) all on CUDA, imgs float32 (B, 3, imgsz, imgsz) in [0, 1].
    """
    bsz = len(decoded_imgs)
    device = decoded_imgs[0].device
    canvas = torch.full((bsz, 3, imgsz, imgsz), PAD_VALUE, dtype=torch.float32, device=device)

    out_boxes = bboxes.clone()
    has_boxes = bboxes.numel() > 0

    for i, img_u8 in enumerate(decoded_imgs):
        _, h, w = img_u8.shape
        if h == imgsz and w == imgsz:
            canvas[i].copy_(img_u8.to(torch.float32) * (1.0 / 255.0))
            continue

        r = min(imgsz / float(h), imgsz / float(w))
        nw = max(1, min(imgsz, int(round(w * r))))
        nh = max(1, min(imgsz, int(round(h * r))))
        pad_left = (imgsz - nw) // 2
        pad_top = (imgsz - nh) // 2

        img_f = img_u8.unsqueeze(0).to(torch.float32) * (1.0 / 255.0)
        if nh != h or nw != w:
            img_f = F.interpolate(img_f, size=(nh, nw), mode="bilinear", align_corners=False)
        canvas[i, :, pad_top : pad_top + nh, pad_left : pad_left + nw] = img_f[0]

        if has_boxes:
            m = batch_idx == i
            if m.any():
                out_boxes[m, 0] = (out_boxes[m, 0] * nw + pad_left) / float(imgsz)
                out_boxes[m, 1] = (out_boxes[m, 1] * nh + pad_top) / float(imgsz)
                out_boxes[m, 2] = out_boxes[m, 2] * (nw / float(imgsz))
                out_boxes[m, 3] = out_boxes[m, 3] * (nh / float(imgsz))

    if not augment:
        return canvas, cls, out_boxes, batch_idx

    # 1. Random Horizontal Flip (per image)
    if fliplr > 0.0:
        flip_mask = torch.rand(bsz, device=device) < fliplr
        if flip_mask.any():
            canvas[flip_mask] = canvas[flip_mask].flip(-1)
            if has_boxes:
                box_flip = flip_mask[batch_idx.long()]
                out_boxes[box_flip, 0] = 1.0 - out_boxes[box_flip, 0]

    # 2. Random Scale & Translate (affine_grid + grid_sample on GPU with exact gray border padding)
    if scale_mag > 0.0 or translate_mag > 0.0:
        s_lo = max(0.5, 1.0 - scale_mag)
        s_hi = 1.0 + scale_mag
        s = torch.empty(bsz, device=device).uniform_(s_lo, s_hi) if scale_mag > 0.0 else torch.ones(bsz, device=device)
        tx = torch.empty(bsz, device=device).uniform_(-translate_mag, translate_mag) if translate_mag > 0.0 else torch.zeros(bsz, device=device)
        ty = torch.empty(bsz, device=device).uniform_(-translate_mag, translate_mag) if translate_mag > 0.0 else torch.zeros(bsz, device=device)

        theta = torch.zeros((bsz, 2, 3), dtype=torch.float32, device=device)
        inv_s = 1.0 / s
        theta[:, 0, 0] = inv_s
        theta[:, 1, 1] = inv_s
        theta[:, 0, 2] = -2.0 * tx * inv_s
        theta[:, 1, 2] = -2.0 * ty * inv_s

        grid = F.affine_grid(theta, size=canvas.shape, align_corners=False)
        canvas = F.grid_sample(
            canvas - PAD_VALUE,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ) + PAD_VALUE

        if has_boxes:
            bi = batch_idx.long()
            sb = s[bi]
            txb = tx[bi]
            tyb = ty[bi]

            cx, cy, bw, bh = out_boxes[:, 0], out_boxes[:, 1], out_boxes[:, 2], out_boxes[:, 3]
            x1 = (cx - 0.5 * bw - 0.5) * sb + 0.5 + txb
            y1 = (cy - 0.5 * bh - 0.5) * sb + 0.5 + tyb
            x2 = (cx + 0.5 * bw - 0.5) * sb + 0.5 + txb
            y2 = (cy + 0.5 * bh - 0.5) * sb + 0.5 + tyb

            orig_area = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
            x1c = x1.clamp(0.0, 1.0)
            y1c = y1.clamp(0.0, 1.0)
            x2c = x2.clamp(0.0, 1.0)
            y2c = y2.clamp(0.0, 1.0)

            nw_b = x2c - x1c
            nh_b = y2c - y1c
            new_area = nw_b * nh_b
            min_sz = 2.0 / float(imgsz)
            keep = (nw_b >= min_sz) & (nh_b >= min_sz) & (new_area >= 0.1 * orig_area.clamp(min=1e-9))

            out_boxes = torch.stack(((x1c + x2c) * 0.5, (y1c + y2c) * 0.5, nw_b, nh_b), dim=1)
            if not keep.all():
                out_boxes = out_boxes[keep]
                cls = cls[keep]
                batch_idx = batch_idx[keep]

    # 3. Vectorized HSV jitter on GPU
    canvas = rgb_to_hsv_and_jitter(canvas, hsv_h, hsv_s, hsv_v)

    # 4. Random Erasing on GPU (gray fill; sample scalars on CPU to avoid CUDA sync)
    if erasing > 0.0:
        for i in range(bsz):
            if np.random.random() < erasing:
                area = imgsz * imgsz
                target_area = float(np.random.uniform(0.02, 0.25)) * area
                aspect = float(np.exp(np.random.uniform(np.log(0.3), np.log(3.3))))
                eh = int(round(np.sqrt(target_area * aspect)))
                ew = int(round(np.sqrt(target_area / aspect)))
                if 1 <= eh < imgsz and 1 <= ew < imgsz:
                    y0 = int(np.random.randint(0, imgsz - eh + 1))
                    x0 = int(np.random.randint(0, imgsz - ew + 1))
                    canvas[i, :, y0 : y0 + eh, x0 : x0 + ew] = PAD_VALUE

    return canvas.clamp_(0.0, 1.0).contiguous(), cls, out_boxes, batch_idx


class GpuRawJpegYOLODataset(YOLODataset):
    """Lightweight YOLODataset returning raw JPEG bytes so CUDA nvJPEG handles decoding on GPU."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["augment"] = False
        kwargs["cache"] = False
        super().__init__(*args, **kwargs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        lbl = self.labels[index]
        im_file = lbl["im_file"]
        raw_jpeg = tvio.read_file(im_file)

        cls_arr = np.asarray(lbl["cls"], dtype=np.float32)
        bboxes_arr = np.asarray(lbl["bboxes"], dtype=np.float32)
        if cls_arr.ndim == 1:
            cls_arr = cls_arr.reshape(-1, 1)
        if bboxes_arr.size == 0:
            bboxes_arr = np.zeros((0, 4), dtype=np.float32)
            cls_arr = np.zeros((0, 1), dtype=np.float32)

        nl = int(bboxes_arr.shape[0])
        return {
            "raw_jpeg": raw_jpeg,
            "im_file": im_file,
            "cls": torch.from_numpy(cls_arr.copy()),
            "bboxes": torch.from_numpy(bboxes_arr.copy()),
            "batch_idx": torch.zeros(nl, dtype=torch.float32),
        }

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        raw_jpegs = [b["raw_jpeg"] for b in batch]
        im_files = [b["im_file"] for b in batch]
        cls = torch.cat([b["cls"] for b in batch], 0)
        bboxes = torch.cat([b["bboxes"] for b in batch], 0)
        batch_idx_list = [b["batch_idx"] + i for i, b in enumerate(batch)]
        batch_idx = torch.cat(batch_idx_list, 0)
        return {
            "raw_jpeg": raw_jpegs,
            "im_file": im_files,
            "cls": cls,
            "bboxes": bboxes,
            "batch_idx": batch_idx,
        }


class GpuOffloadDetectionTrainer(DetectionTrainer):
    """DetectionTrainer offloading JPEG decode, letterbox resize, and augmentations to CUDA."""

    _nvjpeg_fallback_warned = False

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        if mode == "train" and self.device.type == "cuda" and is_cuda_nvjpeg_available():
            LOGGER.info(f"[gpu_pipeline] Using CUDA nvJPEG + GPU augmentation dataset for '{mode}'")
            return GpuRawJpegYOLODataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=False,
                hyp=self.args,
                rect=False,
                cache=False,
                single_cls=self.args.single_cls or False,
                stride=int(gs),
                pad=0.0,
                prefix=f"{mode}: ",
                task=self.args.task,
                classes=self.args.classes,
                data=self.data,
                fraction=self.args.fraction,
            )
        return build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, rect=mode == "val", stride=gs)

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        assert mode in {"train", "val"}, f"Mode must be 'train' or 'val', not {mode}."
        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        shuffle = mode == "train"
        if getattr(dataset, "rect", False) and shuffle and not np.all(dataset.batch_shapes == dataset.batch_shapes[0]):
            shuffle = False
        return build_dataloader(
            dataset,
            batch=batch_size,
            workers=0 if mode == "train" else 0,
            shuffle=shuffle,
            rank=rank,
            drop_last=self.args.compile and mode == "train",
            pin_memory=False,
            device=self.device,
        )

    def preprocess_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        if "raw_jpeg" not in batch:
            return super().preprocess_batch(batch)

        raw_jpegs: list[torch.Tensor] = batch.pop("raw_jpeg")
        im_files: list[str] = batch["im_file"]

        cls = batch["cls"].to(self.device, non_blocking=True)
        bboxes = batch["bboxes"].to(self.device, non_blocking=True)
        batch_idx = batch["batch_idx"].to(self.device, non_blocking=True)

        # Single batched CUDA nvJPEG decode (fast path) with safe per-image fallback
        try:
            decoded = tvio.decode_jpeg(raw_jpegs, mode=tvio.ImageReadMode.RGB, device=self.device)
            if isinstance(decoded, torch.Tensor):
                decoded = [decoded]
        except Exception as exc:
            if not self._nvjpeg_fallback_warned:
                LOGGER.warning(f"[gpu_pipeline] Batched nvJPEG fallback triggered ({exc}); retrying per image.")
                self._nvjpeg_fallback_warned = True
            decoded = []
            for raw_t, fp in zip(raw_jpegs, im_files):
                try:
                    decoded.append(tvio.decode_jpeg(raw_t, mode=tvio.ImageReadMode.RGB, device=self.device))
                except Exception:
                    decoded.append(_decode_single_fallback(raw_t, fp, self.device))

        imgs, cls, bboxes, batch_idx = gpu_letterbox_and_augment(
            decoded,
            cls=cls,
            bboxes=bboxes,
            batch_idx=batch_idx,
            imgsz=int(self.args.imgsz),
            fliplr=float(getattr(self.args, "fliplr", 0.5)),
            scale_mag=float(getattr(self.args, "scale", 0.5)),
            translate_mag=float(getattr(self.args, "translate", 0.1)),
            hsv_h=float(getattr(self.args, "hsv_h", 0.015)),
            hsv_s=float(getattr(self.args, "hsv_s", 0.6)),
            hsv_v=float(getattr(self.args, "hsv_v", 0.4)),
            erasing=float(getattr(self.args, "erasing", 0.1)),
            augment=True,
        )

        batch["img"] = imgs
        batch["cls"] = cls
        batch["bboxes"] = bboxes
        batch["batch_idx"] = batch_idx
        return batch
