"""Fine-grained attribute extraction and OCR adapters (Sections 5.4 & 5.5)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

from src.eval_lab.interfaces import AttributeProfile, OCRSpan
from src.eval_lab.quality import assess_observation_quality, enhance_for_ocr_forensic
from src.fine_grained.gpu_manager import release_gpu_memory

# Deterministic HSV color taxonomy for CCTV lighting conditions
def classify_hsv_color(crop_rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[str, list[str], dict[str, float]]:
    """Classify dominant and secondary colors from RGB pixels using HSV thresholds."""
    if crop_rgb is None or crop_rgb.size == 0:
        return "unknown", [], {}
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    if mask is not None and mask.shape == hsv.shape[:2]:
        pixels = hsv[mask.astype(bool)]
    else:
        # Center-weighted crop (exclude outer 12% background border)
        h, w = hsv.shape[:2]
        y0, y1 = int(h * 0.12), max(int(h * 0.88), int(h * 0.12) + 1)
        x0, x1 = int(w * 0.12), max(int(w * 0.88), int(w * 0.12) + 1)
        pixels = hsv[y0:y1, x0:x1].reshape(-1, 3)

    if pixels.size == 0:
        return "unknown", [], {}

    H = pixels[:, 0].astype(np.int32)  # 0..179
    S = pixels[:, 1].astype(np.int32)  # 0..255
    V = pixels[:, 2].astype(np.int32)  # 0..255
    total = float(len(H))

    counts: dict[str, int] = {
        "black": int(np.sum(V < 58)),
        "white": int(np.sum((V >= 195) & (S < 42))),
        "gray": int(np.sum((V >= 58) & (V < 195) & (S < 42))),
        "red": int(np.sum((S >= 55) & (V >= 55) & ((H <= 10) | (H >= 168)))),
        "orange": int(np.sum((S >= 55) & (V >= 65) & (H > 10) & (H <= 21))),
        "yellow": int(np.sum((S >= 55) & (V >= 75) & (H > 21) & (H <= 35))),
        "green": int(np.sum((S >= 45) & (V >= 45) & (H > 35) & (H <= 85))),
        "blue": int(np.sum((S >= 45) & (V >= 45) & (H > 85) & (H <= 130))),
        "purple": int(np.sum((S >= 45) & (V >= 45) & (H > 130) & (H < 168))),
        "brown": int(np.sum((S >= 42) & (V >= 45) & (V < 145) & (H > 8) & (H <= 24))),
    }
    ratios = {k: round(v / total, 4) for k, v in counts.items() if v > 0}
    ordered = sorted(ratios.items(), key=lambda kv: -kv[1])
    if not ordered:
        return "unknown", [], {}
    primary = ordered[0][0]
    secondary = [k for k, r in ordered[1:4] if r >= 0.06]
    return primary, secondary, ratios


class OpenCVAttributeAdapter:
    """Fast deterministic OpenCV color, component, sticker & shape analyzer (Section 5.4)."""

    model_id = "opencv-hsv-geometry-v1"

    def extract(
        self,
        crop_rgb: np.ndarray,
        category_hint: str | None = None,
        observation_id: str = "",
    ) -> AttributeProfile:
        qual = assess_observation_quality(crop_rgb)
        if not qual.can_resolve_color:
            return AttributeProfile(
                category=category_hint or "unknown",
                primary_color="unknown",
                quality_tier=qual.quality_tier,
                unknown_fields=["primary_color", "pattern", "markings", "components"],
                confidence=qual.overall_score,
                source_model=self.model_id,
                observation_id=observation_id,
            )

        primary, secondary, ratios = classify_hsv_color(crop_rgb)
        h, w = crop_rgb.shape[:2]
        aspect = w / float(max(1, h))
        shape_aspect = "wide_rectangular" if aspect > 1.35 else "tall_vertical" if aspect < 0.72 else "compact_square"

        components: list[str] = []
        markings: list[str] = []
        pattern = "solid"

        # Top-region cap/handle color check (critical for "bottle with yellow cap")
        if h >= 36:
            top_slice = crop_rgb[: max(8, int(h * 0.22)), :]
            top_c, _, top_r = classify_hsv_color(top_slice)
            if top_c not in {"unknown", primary} and top_r.get(top_c, 0.0) >= 0.14:
                components.append(f"{top_c} top/cap")

        # High-contrast small chromatic accent / sticker detection (e.g. red circular sticker on black laptop, red zipper)
        if qual.can_resolve_small_marking:
            hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
            red_mask = (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 168)) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 90)).astype(np.uint8) * 255
            contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            crop_area = float(h * w)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < max(45.0, crop_area * 0.004) or area > crop_area * 0.35:
                    continue
                perim = cv2.arcLength(cnt, True)
                if perim <= 0:
                    continue
                circularity = 4.0 * np.pi * area / (perim * perim)
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if circularity >= 0.65 and primary != "red":
                    markings.append("red circular sticker/marking")
                elif bw > bh * 2.8 and primary != "red":
                    components.append("red horizontal zipper/trim")

            # White vertical stripe / high-contrast pattern check
            white_mask = ((hsv[:, :, 2] >= 210) & (hsv[:, :, 1] <= 38)).astype(np.uint8) * 255
            w_cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            stripe_hits = 0
            for cnt in w_cnts:
                area = cv2.contourArea(cnt)
                if area < max(40.0, crop_area * 0.004) or area > crop_area * 0.20:
                    continue
                _, _, bw, bh = cv2.boundingRect(cnt)
                if bh > bw * 2.2 or bw > bh * 2.2:
                    stripe_hits += 1
            if stripe_hits >= 2 and primary != "white":
                pattern = "striped"
                markings.append("white stripes")

            # Spiral binding check along left margin (periodic bright rings)
            left_strip = cv2.cvtColor(crop_rgb[:, : max(10, int(w * 0.12))], cv2.COLOR_RGB2GRAY)
            row_profile = left_strip.mean(axis=1)
            if len(row_profile) >= 24:
                diff = np.abs(np.diff(row_profile))
                peaks = int(np.sum(diff > 18.0))
                if peaks >= 8:
                    components.append("spiral binding")

        unknowns = []
        if not qual.can_resolve_small_marking:
            unknowns.extend(["markings", "small_components"])
        unknowns.append("material")

        return AttributeProfile(
            category=category_hint or "unknown",
            primary_color=primary,
            secondary_colors=secondary,
            material="unknown",
            pattern=pattern,
            components=components,
            markings=markings,
            visible_text=[],
            shape_aspect=shape_aspect,
            quality_tier=qual.quality_tier,
            unknown_fields=unknowns,
            confidence=round(min(0.95, qual.overall_score), 4),
            source_model=self.model_id,
            observation_id=observation_id,
            raw_description=f"{primary} {category_hint or 'object'} ({shape_aspect}); components={components}; markings={markings}",
        )


class Qwen3VLAttributeAdapter:
    """Structured fine-grained attribute extraction using Qwen/Qwen3-VL-2B-Instruct."""

    def __init__(
        self,
        repo_id: str = "Qwen/Qwen3-VL-2B-Instruct",
        revision: str | None = "89644892e4d85e24eaac8bacfd4f463576704203",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.model_id = "qwen3-vl-2b-instruct"
        self.repo_id = repo_id
        self.revision = revision
        self.device = device if torch.cuda.is_available() else "cpu"
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForImageTextToText, AutoProcessor
        dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
        self._processor = AutoProcessor.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only, dtype=dtype
        ).to(self.device)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    def extract(
        self,
        crop_rgb: np.ndarray,
        category_hint: str | None = None,
        observation_id: str = "",
    ) -> AttributeProfile:
        qual = assess_observation_quality(crop_rgb)
        if qual.quality_tier == "insufficient_detail":
            return AttributeProfile(
                category=category_hint or "unknown",
                quality_tier="insufficient_detail",
                unknown_fields=["primary_color", "material", "pattern", "components", "markings", "visible_text"],
                confidence=qual.overall_score,
                source_model=self.model_id,
                observation_id=observation_id,
                raw_description="Insufficient visual detail to extract reliable attributes.",
            )
        self.load()
        pil = Image.fromarray(crop_rgb).convert("RGB")
        pil.thumbnail((512, 512), Image.Resampling.LANCZOS)
        hint_line = f"Detector hint: {category_hint}. " if category_hint else ""
        prompt = (
            f"{hint_line}Inspect this CCTV object crop strictly based on visible pixels. "
            "Do NOT guess or hallucinate unreadable text or hidden parts; use \"unknown\" or [] when unclear. "
            "Return ONLY valid JSON with keys: "
            "{\"category\": str, \"primary_color\": str, \"secondary_colors\": [str], "
            "\"material\": str, \"pattern\": str, \"components\": [str], \"markings\": [str], \"visible_text\": [str]}."
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": prompt}]}]
        text = self._processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[text], images=[pil], padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            gen = self._model.generate(**inputs, max_new_tokens=160, do_sample=False)
        trimmed = gen[:, inputs["input_ids"].shape[1] :]
        raw = self._processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

        parsed: dict[str, Any] = {}
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = {}

        def _s(key: str, default: str = "unknown") -> str:
            v = parsed.get(key, default)
            return str(v).strip() if v is not None and str(v).strip() else default

        def _lst(key: str) -> list[str]:
            v = parsed.get(key, [])
            if isinstance(v, list):
                return [str(x).strip() for x in v if str(x).strip() and str(x).strip().lower() != "unknown"]
            return []

        unknowns = [k for k in ("category", "primary_color", "material", "pattern") if _s(k) == "unknown"]
        return AttributeProfile(
            category=_s("category", category_hint or "unknown"),
            primary_color=_s("primary_color"),
            secondary_colors=_lst("secondary_colors"),
            material=_s("material"),
            pattern=_s("pattern"),
            components=_lst("components"),
            markings=_lst("markings"),
            visible_text=_lst("visible_text"),
            quality_tier=qual.quality_tier,
            unknown_fields=unknowns,
            confidence=round(qual.overall_score, 4),
            source_model=self.model_id,
            observation_id=observation_id,
            raw_description=raw,
        )


class Florence2AttributeAdapter:
    """Adapter for microsoft/Florence-2-base via native transformers Florence2ForConditionalGeneration."""

    def __init__(
        self,
        repo_id: str = "microsoft/Florence-2-base",
        revision: str | None = "5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.model_id = "florence-2-base"
        self.repo_id = repo_id
        self.revision = revision
        self.device = device if torch.cuda.is_available() else "cpu"
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._processor = AutoProcessor.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self._model = Florence2ForConditionalGeneration.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only, dtype=dtype
        ).to(self.device)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    def run_task(self, crop_rgb: np.ndarray, task_prompt: str = "<MORE_DETAILED_CAPTION>") -> str:
        self.load()
        pil = Image.fromarray(crop_rgb).convert("RGB")
        inputs = self._processor(text=task_prompt, images=pil, return_tensors="pt").to(self.device)
        if "pixel_values" in inputs and self.device.startswith("cuda"):
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
        with torch.no_grad():
            gen = self._model.generate(**inputs, max_new_tokens=128, do_sample=False)
        text = self._processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
        return text

    def extract(
        self,
        crop_rgb: np.ndarray,
        category_hint: str | None = None,
        observation_id: str = "",
    ) -> AttributeProfile:
        qual = assess_observation_quality(crop_rgb)
        caption = self.run_task(crop_rgb, "<MORE_DETAILED_CAPTION>")
        primary, secondary, _ = classify_hsv_color(crop_rgb)
        return AttributeProfile(
            category=category_hint or "unknown",
            primary_color=primary,
            secondary_colors=secondary,
            quality_tier=qual.quality_tier,
            confidence=round(qual.overall_score, 4),
            source_model=self.model_id,
            observation_id=observation_id,
            raw_description=caption,
        )


class PaddleOCRWorkerAdapter:
    """Isolated PaddleOCR adapter running in Python 3.12 .venv-rd (avoids PyTorch/Paddle CUDA conflicts)."""

    model_id = "paddleocr-ppocr"

    def __init__(self, ocr_python: Path | None = None, use_forensic_enhancement: bool = True) -> None:
        root = Path(__file__).resolve().parents[3]
        self.ocr_python = ocr_python or (root / ".venv-rd" / "Scripts" / "python.exe")
        self.worker_script = root / "src" / "fine_grained" / "ocr_worker.py"
        self.use_forensic_enhancement = use_forensic_enhancement

    def recognize_batch(self, items: list[tuple[str, np.ndarray]]) -> dict[str, list[OCRSpan]]:
        """Run PaddleOCR over a batch of (observation_id, crop_rgb) items in one isolated worker call."""
        if not items or not self.ocr_python.exists() or not self.worker_script.exists():
            return {oid: [] for oid, _ in items}
        with tempfile.TemporaryDirectory(prefix="jt_ocr_") as tmp:
            tmp_dir = Path(tmp)
            manifest: list[dict[str, str]] = []
            for idx, (oid, crop_rgb) in enumerate(items):
                qual = assess_observation_quality(crop_rgb)
                if not qual.can_resolve_text and min(crop_rgb.shape[:2]) < 40:
                    continue
                raw_path = tmp_dir / f"{idx}_orig.png"
                cv2.imwrite(str(raw_path), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))
                manifest.append({"id": oid, "variant": "original", "path": str(raw_path)})
                if self.use_forensic_enhancement:
                    enh = enhance_for_ocr_forensic(crop_rgb)
                    enh_path = tmp_dir / f"{idx}_clahe.png"
                    cv2.imwrite(str(enh_path), cv2.cvtColor(enh, cv2.COLOR_RGB2BGR))
                    manifest.append({"id": oid, "variant": "clahe", "path": str(enh_path)})

            if not manifest:
                return {oid: [] for oid, _ in items}
            in_json = tmp_dir / "input.json"
            out_json = tmp_dir / "output.json"
            in_json.write_text(json.dumps(manifest), encoding="utf-8")
            env = dict(os.environ)
            env.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
            proc = subprocess.run(
                [str(self.ocr_python), str(self.worker_script), str(in_json), str(out_json)],
                capture_output=True,
                text=True,
                timeout=240,
                env=env,
            )
            if proc.returncode != 0 or not out_json.exists():
                raise RuntimeError(f"OCR worker failed (rc={proc.returncode}): {proc.stderr[-600:]}")
            raw_out = json.loads(out_json.read_text(encoding="utf-8"))

        grouped: dict[str, list[OCRSpan]] = {oid: [] for oid, _ in items}
        for row in raw_out.get("results", []):
            oid = row["id"]
            variant = row["variant"]
            for sp in row.get("spans", []):
                grouped.setdefault(oid, []).append(
                    OCRSpan(
                        text=str(sp["text"]).strip(),
                        confidence=float(sp["confidence"]),
                        bbox_xyxy=tuple(float(v) for v in sp["bbox_xyxy"]),
                        source_model=self.model_id,
                        observation_id=oid,
                        enhanced_variant=variant,
                    )
                )
        return grouped

    def recognize(self, crop_rgb: np.ndarray, observation_id: str = "") -> list[OCRSpan]:
        return self.recognize_batch([(observation_id, crop_rgb)]).get(observation_id, [])


class Qwen3VLOCRAdapter:
    """VLM-assisted OCR for stylized/curved sticker or book text (strict no-hallucination prompt)."""

    def __init__(self, attr_adapter: Qwen3VLAttributeAdapter | None = None) -> None:
        self.model_id = "qwen3-vl-2b-ocr"
        self._adapter = attr_adapter or Qwen3VLAttributeAdapter()

    def recognize(self, crop_rgb: np.ndarray, observation_id: str = "") -> list[OCRSpan]:
        qual = assess_observation_quality(crop_rgb)
        if not qual.can_resolve_text:
            return []
        self._adapter.load()
        pil = Image.fromarray(crop_rgb).convert("RGB")
        pil.thumbnail((512, 512), Image.Resampling.LANCZOS)
        prompt = (
            "Read ONLY clearly legible printed or handwritten text visible on this object. "
            "Do NOT guess, reconstruct, or invent unreadable words. "
            "If no legible text is present, reply strictly with NONE. "
            "Otherwise list each legible text string on its own line."
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": prompt}]}]
        text = self._adapter._processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self._adapter._processor(text=[text], images=[pil], padding=True, return_tensors="pt").to(self._adapter.device)
        with torch.no_grad():
            gen = self._adapter._model.generate(**inputs, max_new_tokens=64, do_sample=False)
        raw = self._adapter._processor.batch_decode(gen[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()
        if not raw or raw.upper() == "NONE" or "no legible text" in raw.lower():
            return []
        h, w = crop_rgb.shape[:2]
        spans: list[OCRSpan] = []
        for line in raw.splitlines():
            cleaned = line.strip(" -*•\"'`")
            if cleaned and cleaned.upper() != "NONE":
                spans.append(
                    OCRSpan(
                        text=cleaned,
                        confidence=round(min(0.92, qual.overall_score), 4),
                        bbox_xyxy=(0.0, 0.0, float(w), float(h)),
                        source_model=self.model_id,
                        observation_id=observation_id,
                        enhanced_variant="original",
                    )
                )
        return spans
