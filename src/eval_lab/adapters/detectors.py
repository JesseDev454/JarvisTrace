"""Detector adapters (closed-vocab, open-vocab, and SAHI-compatible tiled inference)."""
from __future__ import annotations

from pathlib import Path
import os
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch

from src.eval_lab.interfaces import Detection
from src.eval_lab.metrics import bbox_iou
from src.fine_grained.gpu_manager import release_gpu_memory


def _resolve_local_hf_snapshot(repo_id: str, revision: str | None) -> str | None:
    """Resolve an already-cached local HuggingFace snapshot directory without touching network.

    Allows offline loading when another agent/session populated the snapshot blobs directly
    even if refs/main or non-essential repo metadata files are absent.
    """
    if not revision:
        return None
    cache_root = Path(
        os.environ.get("HF_HUB_CACHE")
        or (Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    )
    snap = cache_root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
    if not snap.is_dir():
        return None
    has_config = (snap / "config.json").is_file()
    has_weights = any(
        f.is_file() and f.suffix in {".safetensors", ".bin"} and f.stat().st_size > 1_000_000
        for f in snap.iterdir()
    )
    return str(snap) if (has_config and has_weights) else None

DEFAULT_PORTABLE_PROMPTS: tuple[str, ...] = (
    "backpack", "handbag", "suitcase", "laptop", "cell phone", "bottle",
    "book", "notebook", "textbook", "wallet", "charger", "power bank",
    "earbud case", "umbrella", "chair", "cup", "box", "helmet", "fan", "clock",
)


def _nms_detections(dets: list[Detection], iou_threshold: float = 0.55) -> list[Detection]:
    """Class-agnostic or same-label greedy NMS across overlapping tiles."""
    if len(dets) <= 1:
        return dets
    ordered = sorted(dets, key=lambda d: -d.confidence)
    kept: list[Detection] = []
    for cand in ordered:
        duplicate = False
        for k in kept:
            if k.label.lower() == cand.label.lower() and bbox_iou(k.bbox_xyxy, cand.bbox_xyxy) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


class UltralyticsDetectorAdapter:
    """Adapter for YOLO11n/s/m, YOLOE-11s/26s-seg, and YOLO-Worldv2."""

    def __init__(
        self,
        model_id: str,
        weights_path: str | Path,
        *,
        open_vocab: bool = False,
        device: str = "cuda:0",
        imgsz: int = 640,
    ) -> None:
        self.model_id = model_id
        self.weights_path = Path(weights_path)
        self.open_vocab = open_vocab
        self.device = device if torch.cuda.is_available() else "cpu"
        self.imgsz = imgsz
        self._model: Any = None
        self._active_prompts: tuple[str, ...] | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO, YOLOE, YOLOWorld
        name = self.weights_path.name.lower()
        if "yoloe" in name:
            self._model = YOLOE(str(self.weights_path))
        elif "world" in name:
            self._model = YOLOWorld(str(self.weights_path))
        else:
            self._model = YOLO(str(self.weights_path))

    def unload(self) -> None:
        self._model = None
        self._active_prompts = None
        release_gpu_memory()

    def detect(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str] | None = None,
        conf_threshold: float = 0.20,
    ) -> list[Detection]:
        self.load()
        if self.open_vocab:
            prompt_tuple = tuple(p.strip() for p in (prompts or DEFAULT_PORTABLE_PROMPTS) if p.strip())
            if prompt_tuple != self._active_prompts:
                if hasattr(self._model, "get_text_pe"):
                    self._model.set_classes(list(prompt_tuple), self._model.get_text_pe(list(prompt_tuple)))
                else:
                    self._model.set_classes(list(prompt_tuple))
                self._active_prompts = prompt_tuple

        # Ultralytics expects BGR numpy arrays or RGB PIL images
        pil_img = Image.fromarray(image_rgb)
        dev = 0 if self.device.startswith("cuda") else "cpu"
        res = self._model.predict(
            pil_img, imgsz=self.imgsz, conf=conf_threshold, iou=0.5, device=dev, verbose=False
        )[0]
        names = res.names
        out: list[Detection] = []
        boxes = res.boxes
        masks = res.masks
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy()
        mask_data = masks.data.detach().cpu().numpy() if masks is not None else None
        for i in range(len(xyxy)):
            cid = int(clss[i])
            lbl = str(names[cid]) if isinstance(names, dict) else str(names[cid])
            out.append(
                Detection(
                    bbox_xyxy=tuple(float(v) for v in xyxy[i]),
                    confidence=float(confs[i]),
                    label=lbl,
                    class_id=cid,
                    source_model=self.model_id,
                    mask=mask_data[i] if mask_data is not None and i < len(mask_data) else None,
                )
            )
        return out


class GroundingDINODetectorAdapter:
    """Adapter for IDEA-Research/grounding-dino-tiny via transformers."""

    def __init__(
        self,
        repo_id: str = "IDEA-Research/grounding-dino-tiny",
        revision: str | None = "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.model_id = "grounding-dino-tiny"
        self.repo_id = repo_id
        self.revision = revision
        self.device = device if torch.cuda.is_available() else "cpu"
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        local_snap = _resolve_local_hf_snapshot(self.repo_id, self.revision)
        if local_snap is not None:
            self._processor = AutoProcessor.from_pretrained(local_snap, local_files_only=True)
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                local_snap, local_files_only=True
            ).to(self.device)
        else:
            self._processor = AutoProcessor.from_pretrained(
                self.repo_id, revision=self.revision, local_files_only=self.local_files_only
            )
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.repo_id, revision=self.revision, local_files_only=self.local_files_only
            ).to(self.device)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    def detect(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str] | None = None,
        conf_threshold: float = 0.22,
    ) -> list[Detection]:
        self.load()
        pil_img = Image.fromarray(image_rgb)
        prompt_list = [p.strip().lower() for p in (prompts or DEFAULT_PORTABLE_PROMPTS) if p.strip()]
        # Grounding DINO expects dot-separated lowercase phrases
        text_prompt = ". ".join(prompt_list) + "."
        inputs = self._processor(images=pil_img, text=text_prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=conf_threshold,
            text_threshold=conf_threshold,
            target_sizes=[(pil_img.height, pil_img.width)],
        )[0]
        out: list[Detection] = []
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        labels = results.get("text_labels", results.get("labels", []))
        for box, sc, lbl in zip(boxes, scores, labels):
            out.append(
                Detection(
                    bbox_xyxy=tuple(float(v) for v in box),
                    confidence=float(sc),
                    label=str(lbl).strip(),
                    source_model=self.model_id,
                )
            )
        return out


class OWLv2DetectorAdapter:
    """Adapter for google/owlv2-base-patch16-ensemble via transformers."""

    def __init__(
        self,
        repo_id: str = "google/owlv2-base-patch16-ensemble",
        revision: str | None = "cfd3195ba4ea9592eec887ded089f4c08eff231d",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.model_id = "owlv2-base-patch16-ensemble"
        self.repo_id = repo_id
        self.revision = revision
        self.device = device if torch.cuda.is_available() else "cpu"
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        local_snap = _resolve_local_hf_snapshot(self.repo_id, self.revision)
        if local_snap is not None:
            self._processor = Owlv2Processor.from_pretrained(local_snap, local_files_only=True)
            self._model = Owlv2ForObjectDetection.from_pretrained(local_snap, local_files_only=True).to(self.device)
        else:
            self._processor = Owlv2Processor.from_pretrained(
                self.repo_id, revision=self.revision, local_files_only=self.local_files_only
            )
            self._model = Owlv2ForObjectDetection.from_pretrained(
                self.repo_id, revision=self.revision, local_files_only=self.local_files_only
            ).to(self.device)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    def detect(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str] | None = None,
        conf_threshold: float = 0.15,
    ) -> list[Detection]:
        self.load()
        pil_img = Image.fromarray(image_rgb)
        prompt_list = [p.strip() for p in (prompts or DEFAULT_PORTABLE_PROMPTS) if p.strip()]
        inputs = self._processor(text=[prompt_list], images=pil_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        target_sizes = torch.tensor([(pil_img.height, pil_img.width)], device=self.device)
        results = self._processor.post_process_grounded_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=conf_threshold, text_labels=[prompt_list]
        )[0]
        out: list[Detection] = []
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        labels = results.get("text_labels", results.get("labels", []))
        for box, sc, lbl in zip(boxes, scores, labels):
            lbl_str = prompt_list[int(lbl)] if isinstance(lbl, (int, np.integer)) else str(lbl)
            out.append(
                Detection(
                    bbox_xyxy=tuple(float(v) for v in box),
                    confidence=float(sc),
                    label=lbl_str,
                    source_model=self.model_id,
                )
            )
        return out


class OmDetTurboDetectorAdapter:
    """Adapter for omlab/omdet-turbo-swin-tiny-hf via transformers."""

    def __init__(
        self,
        repo_id: str = "omlab/omdet-turbo-swin-tiny-hf",
        revision: str | None = "0baefcd002897ce30b1f5e840591fe0e7b99d3fb",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.model_id = "omdet-turbo-swin-tiny"
        self.repo_id = repo_id
        self.revision = revision
        self.device = device if torch.cuda.is_available() else "cpu"
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoProcessor, OmDetTurboForObjectDetection
        self._processor = AutoProcessor.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self._model = OmDetTurboForObjectDetection.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        ).to(self.device)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    def detect(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str] | None = None,
        conf_threshold: float = 0.25,
    ) -> list[Detection]:
        self.load()
        pil_img = Image.fromarray(image_rgb)
        prompt_list = [p.strip() for p in (prompts or DEFAULT_PORTABLE_PROMPTS) if p.strip()]
        inputs = self._processor(images=pil_img, text=[prompt_list], return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        results = self._processor.post_process_grounded_object_detection(
            outputs, text_labels=[prompt_list], target_sizes=[(pil_img.height, pil_img.width)], threshold=conf_threshold
        )[0]
        out: list[Detection] = []
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        labels = results.get("text_labels", results.get("labels", []))
        for box, sc, lbl in zip(boxes, scores, labels):
            out.append(
                Detection(
                    bbox_xyxy=tuple(float(v) for v in box),
                    confidence=float(sc),
                    label=str(lbl),
                    source_model=self.model_id,
                )
            )
        return out


class SAHITiledDetectorWrapper:
    """SAHI-compatible overlapping tiled inference & selective ROI wrapper (Section 5.2).

    Uses ``sahi.slicing.slice_image`` when installed, falling back to an identical
    deterministic overlapping tile grid so tiled evaluation is always reproducible.
    """

    def __init__(
        self,
        base_detector: Any,
        *,
        tile_width: int = 512,
        tile_height: int = 512,
        overlap_ratio: float = 0.22,
        include_full_frame: bool = True,
        nms_iou: float = 0.50,
    ) -> None:
        self.base = base_detector
        self.model_id = f"{base_detector.model_id}+sahi_{tile_width}x{tile_height}"
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.overlap_ratio = overlap_ratio
        self.include_full_frame = include_full_frame
        self.nms_iou = nms_iou

    def _compute_tiles(self, width: int, height: int) -> list[tuple[int, int, int, int]]:
        try:
            from sahi.slicing import get_slice_bboxes
            slices = get_slice_bboxes(
                image_height=height,
                image_width=width,
                slice_height=self.tile_height,
                slice_width=self.tile_width,
                overlap_height_ratio=self.overlap_ratio,
                overlap_width_ratio=self.overlap_ratio,
            )
            return [tuple(int(v) for v in s) for s in slices]
        except Exception:
            step_x = max(64, int(self.tile_width * (1.0 - self.overlap_ratio)))
            step_y = max(64, int(self.tile_height * (1.0 - self.overlap_ratio)))
            xs = list(range(0, max(1, width - self.tile_width + 1), step_x))
            ys = list(range(0, max(1, height - self.tile_height + 1), step_y))
            if not xs or xs[-1] + self.tile_width < width:
                xs.append(max(0, width - self.tile_width))
            if not ys or ys[-1] + self.tile_height < height:
                ys.append(max(0, height - self.tile_height))
            return [(x, y, min(width, x + self.tile_width), min(height, y + self.tile_height)) for y in ys for x in xs]

    def detect(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str] | None = None,
        conf_threshold: float = 0.22,
        roi_xyxy: tuple[int, int, int, int] | None = None,
    ) -> list[Detection]:
        h, w = image_rgb.shape[:2]
        all_dets: list[Detection] = []
        if self.include_full_frame and roi_xyxy is None:
            all_dets.extend(self.base.detect(image_rgb, prompts=prompts, conf_threshold=conf_threshold))

        if roi_xyxy is not None:
            rx1, ry1, rx2, ry2 = [max(0, int(v)) for v in roi_xyxy]
            rx2, ry2 = min(w, rx2), min(h, ry2)
            sub = image_rgb[ry1:ry2, rx1:rx2]
            if sub.size > 0:
                sub_dets = self.base.detect(sub, prompts=prompts, conf_threshold=conf_threshold)
                for d in sub_dets:
                    x1, y1, x2, y2 = d.bbox_xyxy
                    all_dets.append(
                        Detection(
                            bbox_xyxy=(x1 + rx1, y1 + ry1, x2 + rx1, y2 + ry1),
                            confidence=d.confidence,
                            label=d.label,
                            class_id=d.class_id,
                            source_model=self.model_id,
                            metadata={**d.metadata, "tile_mode": "roi"},
                        )
                    )
            return _nms_detections(all_dets, self.nms_iou)

        for tx1, ty1, tx2, ty2 in self._compute_tiles(w, h):
            tile = image_rgb[ty1:ty2, tx1:tx2]
            if tile.size == 0:
                continue
            tile_dets = self.base.detect(tile, prompts=prompts, conf_threshold=conf_threshold)
            for d in tile_dets:
                x1, y1, x2, y2 = d.bbox_xyxy
                all_dets.append(
                    Detection(
                        bbox_xyxy=(x1 + tx1, y1 + ty1, x2 + tx1, y2 + ty1),
                        confidence=d.confidence,
                        label=d.label,
                        class_id=d.class_id,
                        source_model=self.model_id,
                        metadata={**d.metadata, "tile_mode": "sahi"},
                    )
                )
        return _nms_detections(all_dets, self.nms_iou)
