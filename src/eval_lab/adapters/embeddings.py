"""Semantic embedding and cross-modal reranking adapters (Section 5.3)."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.fine_grained.gpu_manager import release_gpu_memory


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class OpenCLIPAdapter:
    """Adapter for OpenCLIP models (ViT-B-32 baseline, ViT-L-14 candidate)."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "cuda:0",
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.model_id = f"openclip-{model_name.lower()}-{pretrained.split('_')[0]}"
        self.device = device if torch.cuda.is_available() else "cpu"
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None
        self.embedding_dim = 512 if "B-32" in model_name else 768

    def load(self) -> None:
        if self._model is not None:
            return
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained, device=self.device
        )
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)
        with torch.no_grad():
            dummy = self._model.encode_text(self._tokenizer(["test"]).to(self.device))
            self.embedding_dim = int(dummy.shape[-1])

    def unload(self) -> None:
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        release_gpu_memory()

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 16) -> np.ndarray:
        self.load()
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i : i + batch_size]
                x = torch.stack([self._preprocess(im.convert("RGB")) for im in batch]).to(self.device)
                feat = self._model.encode_image(x)
                feat = F.normalize(feat.float(), dim=-1)
                chunks.append(feat.cpu().numpy())
        return _l2_normalize(np.vstack(chunks))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.load()
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        with torch.no_grad():
            tok = self._tokenizer(list(texts)).to(self.device)
            feat = self._model.encode_text(tok)
            feat = F.normalize(feat.float(), dim=-1)
            return _l2_normalize(feat.cpu().numpy())


class SigLIP2Adapter:
    """Adapter for google/siglip2-base-patch16-384 and 512 with sigmoid calibration."""

    def __init__(
        self,
        repo_id: str = "google/siglip2-base-patch16-384",
        revision: str | None = "f775b65a79762255128c981547af89addcfe0f88",
        device: str = "cuda:0",
        local_files_only: bool = True,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.model_id = repo_id.split("/")[-1]
        self.device = device if torch.cuda.is_available() else "cpu"
        self.local_files_only = local_files_only
        self.dtype = dtype if self.device.startswith("cuda") else torch.float32
        self._processor: Any = None
        self._model: Any = None
        self.embedding_dim = 768
        self.logit_scale: float = 100.0
        self.logit_bias: float = -10.0

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoProcessor
        self._processor = AutoProcessor.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self._model = AutoModel.from_pretrained(
            self.repo_id,
            revision=self.revision,
            local_files_only=self.local_files_only,
            dtype=self.dtype,
        ).to(self.device)
        self._model.eval()
        if hasattr(self._model, "logit_scale") and self._model.logit_scale is not None:
            self.logit_scale = float(self._model.logit_scale.exp().detach().cpu().item())
        if hasattr(self._model, "logit_bias") and self._model.logit_bias is not None:
            self.logit_bias = float(self._model.logit_bias.detach().cpu().item())
        self.embedding_dim = int(self._model.config.vision_config.hidden_size)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 8) -> np.ndarray:
        self.load()
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = [im.convert("RGB") for im in images[i : i + batch_size]]
                inputs = self._processor(images=batch, return_tensors="pt").to(self.device)
                if "pixel_values" in inputs and self.dtype == torch.float16:
                    inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
                feat = self._model.get_image_features(**inputs)
                if hasattr(feat, "pooler_output"):
                    feat = feat.pooler_output
                feat = F.normalize(feat.float(), dim=-1)
                chunks.append(feat.cpu().numpy())
        return _l2_normalize(np.vstack(chunks))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.load()
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        # SigLIP2 was trained with lowercase prompts and max_length=64 padding="max_length"
        cleaned = [t.strip().lower() for t in texts]
        with torch.no_grad():
            inputs = self._processor(
                text=cleaned, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
            ).to(self.device)
            feat = self._model.get_text_features(**inputs)
            if hasattr(feat, "pooler_output"):
                feat = feat.pooler_output
            feat = F.normalize(feat.float(), dim=-1)
            return _l2_normalize(feat.cpu().numpy())

    def sigmoid_score(self, cosine_scores: np.ndarray) -> np.ndarray:
        """Convert normalized cosine similarity to SigLIP2's native trained sigmoid logit score.

        NOTE: This is an uncalibrated model score, not a calibrated real-world probability,
        but provides a strong natural separation around 0 for negative-query gating.
        """
        logits = cosine_scores * self.logit_scale + self.logit_bias
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


class Qwen3VLEmbeddingAdapter:
    """Adapter for Qwen/Qwen3-VL-Embedding-2B (BF16/FP16 last-token pooling)."""

    def __init__(
        self,
        repo_id: str = "Qwen/Qwen3-VL-Embedding-2B",
        revision: str | None = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
        device: str = "cuda:0",
        local_files_only: bool = True,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.model_id = "qwen3-vl-embedding-2b"
        self.device = device if torch.cuda.is_available() else "cpu"
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None
        self.embedding_dim = 2048

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoProcessor
        dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
        self._processor = AutoProcessor.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self._model = AutoModel.from_pretrained(
            self.repo_id,
            revision=self.revision,
            local_files_only=self.local_files_only,
            dtype=dtype,
        ).to(self.device)
        self._model.eval()
        self.embedding_dim = int(getattr(self._model.config, "hidden_size", 2048))

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu_memory()

    def _pool_last_token(self, hidden: torch.Tensor, attn_mask: torch.Tensor) -> np.ndarray:
        idx = attn_mask.sum(dim=1) - 1
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), idx]
        pooled = F.normalize(pooled.float(), dim=-1)
        return _l2_normalize(pooled.cpu().numpy())

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 2) -> np.ndarray:
        self.load()
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        out: list[np.ndarray] = []
        with torch.no_grad():
            for im in images:
                # Bound max side to 512px to stay well inside 8 GB VRAM
                rgb = im.convert("RGB")
                rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
                msgs = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": "Represent the CCTV object or scene image for visual retrieval."}],
                    },
                    {"role": "user", "content": [{"type": "image", "image": rgb}]},
                ]
                text = self._processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = self._processor(text=[text], images=[rgb], padding=True, return_tensors="pt").to(self.device)
                outputs = self._model(**inputs)
                out.append(self._pool_last_token(outputs.last_hidden_state, inputs["attention_mask"]))
        return _l2_normalize(np.vstack(out))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.load()
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        out: list[np.ndarray] = []
        with torch.no_grad():
            for q in texts:
                msgs = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": "Retrieve CCTV frames or object crops matching the user's description."}],
                    },
                    {"role": "user", "content": [{"type": "text", "text": q.strip()}]},
                ]
                text = self._processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = self._processor(text=[text], padding=True, return_tensors="pt").to(self.device)
                outputs = self._model(**inputs)
                out.append(self._pool_last_token(outputs.last_hidden_state, inputs["attention_mask"]))
        return _l2_normalize(np.vstack(out))


class Qwen3VLRerankerAdapter:
    """Query-conditioned cross-modal reranker using Qwen3-VL-Reranker-2B or Qwen3-VL-2B-Instruct.

    Scores each candidate crop/frame via a single forward pass extracting the
    calibrated softmax margin between ``yes`` and ``no`` tokens (zero multi-token decoding latency!).
    """

    def __init__(
        self,
        repo_id: str = "Qwen/Qwen3-VL-Reranker-2B",
        revision: str | None = "4bd860ac4f15ad1897a214615cccc700f8f71818",
        device: str = "cuda:0",
        local_files_only: bool = True,
        model_id: str | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.model_id = model_id or repo_id.split("/")[-1].lower()
        self.device = device if torch.cuda.is_available() else "cpu"
        self.local_files_only = local_files_only
        self._processor: Any = None
        self._model: Any = None
        self._yes_id: int = 0
        self._no_id: int = 0

    def load(self) -> None:
        if self._model is not None:
            # Fast PCIe H2D reactivation when offloaded to CPU RAM
            cur_dev = str(next(self._model.parameters()).device)
            if cur_dev != self.device:
                self._model.to(self.device)
            self._model.eval()
            return
        from transformers import AutoModelForImageTextToText, AutoProcessor
        dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
        self._processor = AutoProcessor.from_pretrained(
            self.repo_id, revision=self.revision, local_files_only=self.local_files_only
        )
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.repo_id,
            revision=self.revision,
            local_files_only=self.local_files_only,
            dtype=dtype,
        ).to(self.device)
        self._model.eval()
        tok = self._processor.tokenizer
        self._yes_id = tok.convert_tokens_to_ids("yes")
        self._no_id = tok.convert_tokens_to_ids("no")
        if self._yes_id is None or self._yes_id < 0:
            self._yes_id = tok.encode("yes", add_special_tokens=False)[0]
        if self._no_id is None or self._no_id < 0:
            self._no_id = tok.encode("no", add_special_tokens=False)[0]

    def unload(self, *, offload_to_cpu: bool = False) -> None:
        if offload_to_cpu and self._model is not None:
            self._model.to("cpu")
            release_gpu_memory()
            return
        self._model = None
        self._processor = None
        release_gpu_memory()

    def score(self, query: str, images: Sequence[Image.Image]) -> list[float]:
        """Return single-pass yes/(yes+no) logit scores in [0, 1] for each image."""
        self.load()
        scores: list[float] = []
        sys_prompt = (
            "You are a strict forensic CCTV evidence verifier. Judge whether the image CLEARLY and UNAMBIGUOUSLY shows "
            "the exact object category AND every requested color, part, sticker, text, wheel/handle feature, and spatial or carrying state "
            "in the Query. Answer ONLY 'yes' or 'no'. "
            "Answer 'no' if: (1) the object is merely a lookalike (e.g., a red bucket/cylinder without wheels is NOT a red wheeled suitcase; "
            "a bag resting on the floor is NOT a person carrying a case), (2) any requested color/sticker/zipper/text is absent or contradicts the image, "
            "or (3) the image is too blurry/distant to confirm the requested details."
        )
        with torch.no_grad():
            for im in images:
                rgb = im.convert("RGB")
                rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": rgb},
                            {"type": "text", "text": f"Query: {query.strip()}\nDoes this image match the query? Answer yes or no."},
                        ],
                    },
                ]
                prompt = self._processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = self._processor(text=[prompt], images=[rgb], padding=True, return_tensors="pt").to(self.device)
                logits = self._model(**inputs).logits[0, -1]
                yes_l = float(logits[self._yes_id].float().item())
                no_l = float(logits[self._no_id].float().item())
                # Also check capitalized Yes/No tokens in case Instruct prefers title case
                tok = self._processor.tokenizer
                cap_yes = tok.encode("Yes", add_special_tokens=False)[0]
                cap_no = tok.encode("No", add_special_tokens=False)[0]
                yes_best = max(yes_l, float(logits[cap_yes].float().item()))
                no_best = max(no_l, float(logits[cap_no].float().item()))
                diff = max(-40.0, min(40.0, yes_best - no_best))
                prob = 1.0 / (1.0 + math.exp(-diff))
                scores.append(round(prob, 5))
        return scores
