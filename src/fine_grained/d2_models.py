"""Pinned offline model factory and GPU lifecycle adapters for Gate D.2 runtime services.

Centralizes exact model revisions, SHA-256 verification for auxiliary checkpoints
(PP-OCRv6 Small ONNX, RAFT Small), cross-platform Hugging Face snapshot resolution
(Windows host & Linux Docker container), and cooperative GPUResourceManager integration.
No network downloads are performed at runtime (``local_files_only=True`` enforced).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
import yaml

from src.eval_lab.interfaces import Detection
from src.fine_grained.gpu_manager import GPUResourceManager, get_gpu_manager, release_gpu_memory

logger = logging.getLogger(__name__)

# ---- Frozen Gate D.2 Model Stack Pins (matches MODEL_REGISTRY.json & PHYSICAL_EVALUATION_FREEZE.json) ----
GATE_D2_STACK_VERSION = "gate-d2-v1"

OMDET_REPO = "omlab/omdet-turbo-swin-tiny-hf"
OMDET_REV = "0baefcd002897ce30b1f5e840591fe0e7b99d3fb"

GDINO_REPO = "IDEA-Research/grounding-dino-tiny"
GDINO_REV = "a2bb814dd30d776dcf7e30523b00659f4f141c71"

SAM2_REPO = "facebook/sam2.1-hiera-tiny"
SAM2_REV = "de431c4043854a71d8101e17995dfe596bf101a5"

SIGLIP2_384_REPO = "google/siglip2-base-patch16-384"
SIGLIP2_384_REV = "f775b65a79762255128c981547af89addcfe0f88"
SIGLIP2_384_VERSION = f"siglip2-base-patch16-384@{SIGLIP2_384_REV[:12]}"

QWEN_VL_REPO = "Qwen/Qwen3-VL-2B-Instruct"
QWEN_VL_REV = "89644892e4d85e24eaac8bacfd4f463576704203"
QWEN_VL_VERSION = f"qwen3-vl-2b-instruct@{QWEN_VL_REV[:12]}"

RAFT_SHA256 = "01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27"
PPOCRV6_DET_REV = "28fe5895c24fd108c19eb3e8479f4ab385fbfc62"
PPOCRV6_REC_REV = "b8f84f0b80c529de40b4fbb3544b84fa7233a513"
PPOCRV6_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    "det": {
        "inference.onnx": "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
        "inference.yml": "193f435274bf9f0b5f71a929bbfbcf148282df7e633b34e7c373e8f44741b516",
    },
    "rec": {
        "inference.onnx": "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
        "inference.yml": "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
    },
}

# Standard portable-object detection prompts validated in Gate D / D.1
D2_PRIMARY_PROMPTS: tuple[str, ...] = (
    "backpack",
    "bag",
    "laptop",
    "book",
    "notebook",
    "textbook",
    "phone",
    "water bottle",
    "earbud case",
    "power bank",
    "charger",
    "wallet",
    "chair",
    "suitcase",
    "umbrella",
    "person",
)

D2_UNFAMILIAR_PROMPTS: tuple[str, ...] = (
    "book",
    "notebook",
    "textbook",
    "charger",
    "wallet",
    "power bank",
    "earbud case",
)
# Backward-compatible alias for specialist unfamiliar prompts
D2_SPECIALIST_PROMPTS: tuple[str, ...] = D2_UNFAMILIAR_PROMPTS


def pinned_model_manifest() -> dict[str, dict[str, Any]]:
    """Return the exact frozen model versions active in Gate D.2 runtime services."""
    return {
        "stack_version": {"id": GATE_D2_STACK_VERSION},
        "detector_primary": {"repo_id": OMDET_REPO, "revision": OMDET_REV, "license": "Apache-2.0"},
        "detector_specialist": {"repo_id": GDINO_REPO, "revision": GDINO_REV, "license": "Apache-2.0"},
        "segmentation": {"repo_id": SAM2_REPO, "revision": SAM2_REV, "license": "Apache-2.0"},
        "semantic_embedder": {
            "repo_id": SIGLIP2_384_REPO,
            "revision": SIGLIP2_384_REV,
            "version": SIGLIP2_384_VERSION,
            "dim": 768,
            "license": "Apache-2.0",
        },
        "visual_verifier": {
            "repo_id": QWEN_VL_REPO,
            "revision": QWEN_VL_REV,
            "version": QWEN_VL_VERSION,
            "license": "Apache-2.0",
        },
        "ocr": {
            "engine": "pp-ocrv6-small-onnx",
            "det_revision": PPOCRV6_DET_REV,
            "rec_revision": PPOCRV6_REC_REV,
            "license": "Apache-2.0",
        },
        "optical_flow": {
            "engine": "torchvision-raft-small",
            "weights_sha256": RAFT_SHA256,
            "license": "BSD-3-Clause",
        },
    }


def resolve_hf_snapshot(repo_id: str, revision: str) -> Path:
    """Resolve an offline Hugging Face snapshot directory across Windows & Linux Docker mounts."""
    candidates: list[Path] = []
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(Path(val))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        candidates.append(Path(hf_home) / "hub")
    candidates.extend([
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("/root/.cache/huggingface/hub"),
    ])
    folder_name = "models--" + repo_id.replace("/", "--")
    for hub in candidates:
        snap = hub / folder_name / "snapshots" / revision
        if snap.is_dir():
            return snap
    raise FileNotFoundError(
        f"Offline pinned snapshot not found for {repo_id}@{revision} "
        f"(searched {[str(c) for c in candidates]})"
    )


def resolve_aux_models_dir() -> Path:
    """Locate auxiliary pinned weights (raft.pth, PP-OCRv6 ONNX) offline."""
    env_dir = os.environ.get("JARVISTRACE_AUX_MODELS_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p
    root = Path(__file__).resolve().parents[2]
    for cand in (Path("/app/aux_models"), root / "outputs" / "GateC", root / "models" / "aux"):
        if cand.is_dir():
            return cand
    return root / "outputs" / "GateC"


def _verify_file_sha256(path: Path, expected_sha256: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Pinned weight file missing: {path}")
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    return path


class OfflineOmDetTurboAdapter:
    """Offline OmDet-Turbo detector validating pinned Swin backbone config without Hub lookups."""

    def __init__(
        self,
        repo_id: str = OMDET_REPO,
        revision: str = OMDET_REV,
        device: str = "cuda:0",
    ) -> None:
        self.model_id = f"omdet-turbo-swin-tiny@{revision[:12]}"
        self.repo_id = repo_id
        self.revision = revision
        self.device = device if torch.cuda.is_available() else "cpu"
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, OmDetTurboConfig

        snap = resolve_hf_snapshot(self.repo_id, self.revision)
        cfg = json.loads((snap / "config.json").read_bytes())
        kwargs = cfg.pop("backbone_kwargs", {})
        config = OmDetTurboConfig.from_dict(cfg)
        if config.backbone_config.backbone != cfg["backbone"] or any(
            getattr(config.backbone_config, k) != v for k, v in kwargs.items()
        ):
            raise ValueError("OmDet-Turbo offline backbone settings mismatch")
        self._processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            snap, config=config, local_files_only=True
        ).to(self.device).eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    @torch.inference_mode()
    def detect(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str] = D2_PRIMARY_PROMPTS,
        conf_threshold: float = 0.18,
    ) -> list[Detection]:
        self.load()
        pil = Image.fromarray(image_rgb)
        plist = [p.strip() for p in prompts if p.strip()]
        inputs = self._processor(images=pil, text=[plist], return_tensors="pt").to(self.device)
        outputs = self._model(**inputs)
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            text_labels=[plist],
            target_sizes=[(pil.height, pil.width)],
            threshold=conf_threshold,
        )[0]
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        labels = results.get("text_labels", results.get("labels", []))
        out: list[Detection] = []
        for box, sc, lbl in zip(boxes, scores, labels):
            lbl_str = plist[int(lbl)] if isinstance(lbl, (int, np.integer)) else str(lbl)
            out.append(
                Detection(
                    bbox_xyxy=tuple(float(v) for v in box),
                    confidence=float(sc),
                    label=lbl_str,
                    source_model=self.model_id,
                )
            )
        return out


class OfflineGroundingDINOAdapter:
    """Offline Grounding DINO Tiny specialist detector pinned by revision."""

    def __init__(
        self,
        repo_id: str = GDINO_REPO,
        revision: str = GDINO_REV,
        device: str = "cuda:0",
    ) -> None:
        self.model_id = f"grounding-dino-tiny@{revision[:12]}"
        self.repo_id = repo_id
        self.revision = revision
        self.device = device if torch.cuda.is_available() else "cpu"
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        snap = resolve_hf_snapshot(self.repo_id, self.revision)
        self._processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            snap, local_files_only=True
        ).to(self.device).eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    @torch.inference_mode()
    def detect(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str] = D2_SPECIALIST_PROMPTS,
        conf_threshold: float = 0.18,
    ) -> list[Detection]:
        self.load()
        pil = Image.fromarray(image_rgb)
        text = ". ".join(p.strip() for p in prompts if p.strip()) + "."
        inputs = self._processor(images=pil, text=text, return_tensors="pt").to(self.device)
        outputs = self._model(**inputs)
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=conf_threshold,
            text_threshold=conf_threshold,
            target_sizes=[(pil.height, pil.width)],
        )[0]
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        labels = results.get("text_labels", results.get("labels", []))
        out: list[Detection] = []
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


class OfflineSAM2Adapter:
    """Offline SAM 2.1 Hiera Tiny promptable segmentation adapter."""

    def __init__(
        self,
        repo_id: str = SAM2_REPO,
        revision: str = SAM2_REV,
        device: str = "cuda:0",
    ) -> None:
        self.model_id = f"sam2.1-hiera-tiny@{revision[:12]}"
        self.repo_id = repo_id
        self.revision = revision
        self.device = device if torch.cuda.is_available() else "cpu"
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import Sam2Model, Sam2Processor

        snap = resolve_hf_snapshot(self.repo_id, self.revision)
        self._processor = Sam2Processor.from_pretrained(snap, local_files_only=True)
        self._model = Sam2Model.from_pretrained(snap, local_files_only=True).to(self.device).eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    @torch.inference_mode()
    def segment_box(self, image_rgb: np.ndarray, bbox_xyxy: Sequence[float]) -> tuple[np.ndarray, float]:
        self.load()
        pil = Image.fromarray(image_rgb).convert("RGB")
        box = [[[float(v) for v in bbox_xyxy]]]
        inputs = self._processor(images=pil, input_boxes=box, return_tensors="pt").to(self.device)
        outputs = self._model(**inputs)
        masks = self._processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"]
        )[0]
        scores = outputs.iou_scores.detach().cpu().numpy()[0, 0]
        best_idx = int(np.argmax(scores))
        best_mask = masks[0, best_idx].numpy().astype(bool)
        return best_mask, float(scores[best_idx])


class OfflineSigLIP2Adapter:
    """Offline SigLIP 2 Base Patch16 384 semantic embedder (768-dim L2-normalized)."""

    def __init__(
        self,
        repo_id: str = SIGLIP2_384_REPO,
        revision: str = SIGLIP2_384_REV,
        device: str = "cuda:0",
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.model_id = SIGLIP2_384_VERSION
        self.embedding_dim = 768
        self.device = device if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoProcessor

        snap = resolve_hf_snapshot(self.repo_id, self.revision)
        self._processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
        self._model = AutoModel.from_pretrained(
            snap, local_files_only=True, dtype=self.dtype
        ).to(self.device).eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    @staticmethod
    def _l2_norm(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.clip(norms, 1e-12, None)

    @staticmethod
    def _extract_tensor(out: Any) -> torch.Tensor:
        if isinstance(out, torch.Tensor):
            return out
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, "image_embeds") and out.image_embeds is not None:
            return out.image_embeds
        if hasattr(out, "text_embeds") and out.text_embeds is not None:
            return out.text_embeds
        return out[0]

    @torch.inference_mode()
    def encode_images(self, images_rgb: Sequence[np.ndarray | Image.Image], batch_size: int = 16) -> np.ndarray:
        self.load()
        if not images_rgb:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        pils = [im if isinstance(im, Image.Image) else Image.fromarray(im).convert("RGB") for im in images_rgb]
        vecs: list[np.ndarray] = []
        for i in range(0, len(pils), batch_size):
            batch = pils[i : i + batch_size]
            inputs = self._processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
            feat = self._extract_tensor(self._model.get_image_features(**inputs)).float().cpu().numpy()
            vecs.append(self._l2_norm(feat))
        return np.vstack(vecs).astype(np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.load()
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        inputs = self._processor(
            text=list(texts), padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        feat = self._extract_tensor(self._model.get_text_features(**inputs)).float().cpu().numpy()
        return self._l2_norm(feat).astype(np.float32)


class OfflineQwenVerifierAdapter:
    """Offline Qwen3-VL-2B-Instruct single-pass Yes/No visual verifier."""

    def __init__(
        self,
        repo_id: str = QWEN_VL_REPO,
        revision: str = QWEN_VL_REV,
        device: str = "cuda:0",
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.model_id = QWEN_VL_VERSION
        self.device = device if torch.cuda.is_available() else "cpu"
        self._inner: Any = None

    def load(self) -> None:
        if self._inner is not None:
            return
        from src.eval_lab.adapters.embeddings import Qwen3VLRerankerAdapter

        snap = resolve_hf_snapshot(self.repo_id, self.revision)
        # Pass exact local snapshot path so offline loading never queries HF Hub
        self._inner = Qwen3VLRerankerAdapter(
            repo_id=str(snap),
            revision=None,
            device=self.device,
            local_files_only=True,
            model_id=self.model_id,
        )
        self._inner.load()

    def unload(self) -> None:
        if self._inner is not None:
            self._inner.unload()
            self._inner = None
        release_gpu_memory()

    def score(self, query: str, images: Sequence[np.ndarray | Image.Image]) -> list[float]:
        self.load()
        pils = [im if isinstance(im, Image.Image) else Image.fromarray(im).convert("RGB") for im in images]
        return [float(x) for x in self._inner.score(query, pils)]


class OfflinePPOCRv6Adapter:
    """CPU-only PP-OCRv6 Small ONNX adapter verified against SHA-256 receipts (zero GPU contention)."""

    def __init__(self, aux_dir: Path | None = None, *, num_threads: int = 3, allow_fallback: bool = False) -> None:
        self.aux_dir = aux_dir or resolve_aux_models_dir()
        self.num_threads = int(num_threads)
        self.allow_fallback = bool(allow_fallback)
        self.model_id = f"pp-ocrv6-small-onnx@{PPOCRV6_REC_REV[:12]}"
        self._ocr: Any = None
        self._mode: str = "unloaded"

    def load(self) -> None:
        if self._ocr is not None:
            return
        from rapidocr_onnxruntime import RapidOCR

        det_dir = self.aux_dir / "small_det"
        rec_dir = self.aux_dir / "small_rec"
        det_rec = self.aux_dir / "small_det.receipt.json"
        rec_rec = self.aux_dir / "small_rec.receipt.json"
        if det_dir.is_dir() and rec_dir.is_dir() and det_rec.is_file() and rec_rec.is_file():
            options: dict[str, Any] = {}
            for task, folder, rfile, expected_rev in (
                ("det", det_dir, det_rec, PPOCRV6_DET_REV),
                ("rec", rec_dir, rec_rec, PPOCRV6_REC_REV),
            ):
                receipt = json.loads(rfile.read_bytes())
                if receipt.get("revision") != expected_rev:
                    raise ValueError(
                        f"PP-OCRv6 {task} receipt revision mismatch: expected {expected_rev}, got {receipt.get('revision')}"
                    )
                for fname, pinned_sha in PPOCRV6_EXPECTED_SHA256[task].items():
                    rec_sha = str((receipt.get("files") or {}).get(fname, ""))
                    if rec_sha.lower() != pinned_sha.lower():
                        raise ValueError(
                            f"PP-OCRv6 {task}/{fname} receipt SHA-256 mismatch: expected {pinned_sha}, got {rec_sha}"
                        )
                    _verify_file_sha256(folder / fname, pinned_sha)
                options[f"{task}_model_path"] = str((folder / "inference.onnx").resolve())
            alphabet = yaml.safe_load((rec_dir / "inference.yml").read_bytes())["PostProcess"]["character_dict"]
            # Write dictionary into a writable temp path (aux_dir may be mounted read-only in Docker!)
            import tempfile
            dict_path = Path(tempfile.gettempdir()) / "jt_ppocrv6_small_keys.txt"
            dict_path.write_text("\n".join(alphabet), encoding="utf-8")
            options["rec_keys_path"] = str(dict_path)
            options.update(det_thresh=0.2, det_box_thresh=0.45, det_unclip_ratio=1.4)
            model = RapidOCR(intra_op_num_threads=self.num_threads, inter_op_num_threads=1, **options)
            chars = ["blank"] + alphabet + [" "]
            width = model.text_rec.session.session.get_outputs()[0].shape[-1]
            if width == len(chars) - 1:
                chars.pop()
            if width != len(chars):
                raise ValueError(f"Unexpected PP-OCRv6 CTC alphabet width {width} != {len(chars)}")
            model.text_rec.postprocess_op.character = chars
            model.text_rec.postprocess_op.dict = {c: i for i, c in enumerate(chars)}
            self._ocr = model
            self._mode = "pp-ocrv6-small"
        elif self.allow_fallback:
            logger.warning("PP-OCRv6 aux directory unavailable at %s; explicit fallback to bundled RapidOCR PP-OCRv4", self.aux_dir)
            self._ocr = RapidOCR(intra_op_num_threads=self.num_threads, inter_op_num_threads=1)
            self._mode = "rapidocr-ppocrv4-fallback"
            self.model_id = "rapidocr-ppocrv4-fallback"
        else:
            raise FileNotFoundError(
                f"Pinned PP-OCRv6 Small ONNX assets missing at {self.aux_dir} "
                "(fail-closed; set allow_fallback=True only for non-frozen dev/test)."
            )

    def unload(self) -> None:
        self._ocr = None

    def read_text(self, image_rgb: np.ndarray) -> str:
        self.load()
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        res, _ = self._ocr(bgr, use_cls=False)
        return " ".join(str(s[1]) for s in (res or []) if s and len(s) >= 2).strip()


class OfflineRAFTSmallAdapter:
    """Offline TorchVision RAFT Small optical-flow adapter verified by SHA-256."""

    def __init__(self, aux_dir: Path | None = None, device: str = "cuda:0") -> None:
        self.aux_dir = aux_dir or resolve_aux_models_dir()
        self.model_id = f"raft-small@{RAFT_SHA256[:12]}"
        self.device = device if torch.cuda.is_available() else "cpu"
        self._net: Any = None
        self._transform: Any = None

    def load(self) -> None:
        if self._net is not None:
            return
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        wpath = _verify_file_sha256(self.aux_dir / "raft.pth", RAFT_SHA256)
        net = raft_small(weights=None)
        net.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
        self._net = net.to(self.device).eval()
        self._transform = Raft_Small_Weights.C_T_V2.transforms()

    def unload(self) -> None:
        self._net = None
        self._transform = None
        release_gpu_memory()

    @torch.inference_mode()
    def flow_between(self, rgb1: np.ndarray, rgb2: np.ndarray, *, target_size: tuple[int, int] = (960, 536)) -> np.ndarray:
        """Compute background-subtracted optical flow [H, W, 2] in original pixel units."""
        self.load()
        h, w = rgb1.shape[:2]
        tw, th = target_size
        im1 = cv2.resize(rgb1, (tw, th))
        im2 = cv2.resize(rgb2, (tw, th))
        t1 = torch.from_numpy(im1).permute(2, 0, 1)[None].to(self.device)
        t2 = torch.from_numpy(im2).permute(2, 0, 1)[None].to(self.device)
        p1, p2 = self._transform(t1, t2)
        flow = self._net(p1, p2)[-1][0].permute(1, 2, 0).detach().cpu().numpy()
        flow_orig = cv2.resize(flow, (w, h))
        flow_orig[..., 0] *= float(w) / float(tw)
        flow_orig[..., 1] *= float(h) / float(th)
        med = np.median(flow_orig.reshape(-1, 2), axis=0)
        return (flow_orig - med[None, None, :]).astype(np.float32)


class GateD2ModelPool:
    """Coordinated single-GPU model pool routing every GPU adapter through GPUResourceManager."""

    def __init__(
        self,
        *,
        gpu_manager: GPUResourceManager | None = None,
        aux_dir: Path | None = None,
        detector_primary: Any | None = None,
        detector_specialist: Any | None = None,
        segmenter: Any | None = None,
        embedder: Any | None = None,
        verifier: Any | None = None,
        ocr: Any | None = None,
        flow: Any | None = None,
    ) -> None:
        self.gpu_manager = gpu_manager or get_gpu_manager()
        self.aux_dir = aux_dir or resolve_aux_models_dir()
        self._det_primary = detector_primary or OfflineOmDetTurboAdapter()
        self._det_specialist = detector_specialist or OfflineGroundingDINOAdapter()
        self._segmenter = segmenter or OfflineSAM2Adapter()
        self._embedder = embedder or OfflineSigLIP2Adapter()
        self._verifier = verifier or OfflineQwenVerifierAdapter()
        self._ocr = ocr or OfflinePPOCRv6Adapter(aux_dir=self.aux_dir)
        self._flow = flow or OfflineRAFTSmallAdapter(aux_dir=self.aux_dir)

    def _acquire_gpu(self, slot: str, adapter: Any, *, est_vram_mb: float, pinned: bool = False) -> Any:
        key = f"d2:{slot}:{getattr(adapter, 'model_id', slot)}"

        def _loader(device: str) -> Any:
            if hasattr(adapter, "device"):
                adapter.device = device
            if hasattr(adapter, "load"):
                adapter.load()
            return adapter

        def _unloader(obj: Any) -> None:
            if hasattr(obj, "unload"):
                obj.unload()

        return self.gpu_manager.acquire(
            key,
            _loader,
            estimated_vram_mb=est_vram_mb,
            pinned=pinned,
            unload_fn=_unloader,
        )

    def detector_primary(self) -> Any:
        return self._acquire_gpu("omdet", self._det_primary, est_vram_mb=950.0)

    def detector_specialist(self) -> Any:
        return self._acquire_gpu("gdino", self._det_specialist, est_vram_mb=1350.0)

    def segmenter(self) -> Any:
        return self._acquire_gpu("sam2", self._segmenter, est_vram_mb=550.0)

    def embedder(self) -> Any:
        return self._acquire_gpu("siglip2", self._embedder, est_vram_mb=850.0)

    def verifier(self) -> Any:
        return self._acquire_gpu("qwen_vl", self._verifier, est_vram_mb=4300.0)

    def flow(self) -> Any:
        return self._acquire_gpu("raft", self._flow, est_vram_mb=350.0)

    def ocr(self) -> Any:
        # CPU-only — zero GPU contention
        if hasattr(self._ocr, "load"):
            self._ocr.load()
        return self._ocr

    def unload_indexing_models(self) -> None:
        """Evict heavy indexing-only GPU models (OmDet, GDINO, SAM2, RAFT) so search stays responsive."""
        for prefix in ("d2:omdet:", "d2:gdino:", "d2:sam2:", "d2:raft:"):
            for mid in list(self.gpu_manager._loaded.keys()):
                if mid.startswith(prefix):
                    self.gpu_manager.unload(mid)
        release_gpu_memory()
