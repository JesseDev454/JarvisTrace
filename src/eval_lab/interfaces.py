"""Standardized adapter interfaces for the JARVIS Trace Unified Evaluation Laboratory."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np
from PIL import Image


@dataclass
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    label: str
    class_id: int | None = None
    source_model: str = ""
    mask: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "confidence": round(float(self.confidence), 5),
            "label": self.label,
            "class_id": self.class_id,
            "source_model": self.source_model,
            "has_mask": self.mask is not None,
            "metadata": self.metadata,
        }


@dataclass
class OCRSpan:
    text: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    source_model: str = ""
    observation_id: str = ""
    enhanced_variant: str = "original"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": round(float(self.confidence), 5),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "source_model": self.source_model,
            "observation_id": self.observation_id,
            "enhanced_variant": self.enhanced_variant,
        }


@dataclass
class AttributeProfile:
    category: str = "unknown"
    primary_color: str = "unknown"
    secondary_colors: list[str] = field(default_factory=list)
    material: str = "unknown"
    pattern: str = "unknown"
    components: list[str] = field(default_factory=list)
    markings: list[str] = field(default_factory=list)
    visible_text: list[str] = field(default_factory=list)
    shape_aspect: str = "unknown"
    quality_tier: str = "unknown"
    unknown_fields: list[str] = field(default_factory=list)
    confidence: float = 0.0
    source_model: str = ""
    observation_id: str = ""
    raw_description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "primary_color": self.primary_color,
            "secondary_colors": self.secondary_colors,
            "material": self.material,
            "pattern": self.pattern,
            "components": self.components,
            "markings": self.markings,
            "visible_text": self.visible_text,
            "shape_aspect": self.shape_aspect,
            "quality_tier": self.quality_tier,
            "unknown_fields": self.unknown_fields,
            "confidence": round(float(self.confidence), 5),
            "source_model": self.source_model,
            "observation_id": self.observation_id,
            "raw_description": self.raw_description,
        }


@dataclass
class LocalMatchResult:
    num_keypoints_a: int
    num_keypoints_b: int
    num_matches: int
    num_inliers: int
    inlier_ratio: float
    geometric_verified: bool
    score: float
    latency_ms: float
    source_model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_keypoints_a": self.num_keypoints_a,
            "num_keypoints_b": self.num_keypoints_b,
            "num_matches": self.num_matches,
            "num_inliers": self.num_inliers,
            "inlier_ratio": round(float(self.inlier_ratio), 4),
            "geometric_verified": bool(self.geometric_verified),
            "score": round(float(self.score), 4),
            "latency_ms": round(float(self.latency_ms), 2),
            "source_model": self.source_model,
        }


@dataclass
class TrackObservation:
    track_id: int
    frame_idx: int
    timestamp_s: float
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    label: str
    class_id: int | None = None


class DetectorAdapter(Protocol):
    model_id: str

    def detect(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str] | None = None,
        conf_threshold: float = 0.25,
    ) -> list[Detection]: ...


class EmbeddingAdapter(Protocol):
    model_id: str
    embedding_dim: int

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray: ...

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...


class RerankerAdapter(Protocol):
    model_id: str

    def score(self, query: str, images: Sequence[Image.Image]) -> list[float]: ...


class OCRAdapter(Protocol):
    model_id: str

    def recognize(self, crop_rgb: np.ndarray, observation_id: str = "") -> list[OCRSpan]: ...


class AttributeAdapter(Protocol):
    model_id: str

    def extract(
        self,
        crop_rgb: np.ndarray,
        category_hint: str | None = None,
        observation_id: str = "",
    ) -> AttributeProfile: ...


class AppearanceAdapter(Protocol):
    model_id: str
    embedding_dim: int

    def encode_crops(self, crops: Sequence[Image.Image]) -> np.ndarray: ...


class LocalMatcherAdapter(Protocol):
    model_id: str

    def match(self, img_a_rgb: np.ndarray, img_b_rgb: np.ndarray) -> LocalMatchResult: ...


class SegmentationAdapter(Protocol):
    model_id: str

    def segment_box(
        self,
        image_rgb: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
    ) -> tuple[np.ndarray, float]: ...
