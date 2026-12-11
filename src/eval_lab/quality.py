"""Real-world CCTV image quality scoring and forensic-safe enhancement (Section 13).

Never applies generative super-resolution or detail hallucination.
Explicitly flags when pixel dimensions, blur, exposure, or compression prevent
reliable recognition of stickers, text, logos, or surface markings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class ObservationQuality:
    pixel_width: int
    pixel_height: int
    pixel_area: int
    sharpness_laplacian: float
    blur_score: float  # 0.0 = sharp, 1.0 = severely blurred
    exposure_mean: float
    underexposed_ratio: float
    overexposed_ratio: float
    dynamic_range: float
    compression_blockiness: float
    occlusion_proxy: float
    overall_score: float  # 0.0 .. 1.0
    quality_tier: str  # high | medium | low | insufficient_detail
    can_resolve_category: bool
    can_resolve_color: bool
    can_resolve_small_marking: bool
    can_resolve_text: bool
    limiting_factors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pixel_width": self.pixel_width,
            "pixel_height": self.pixel_height,
            "pixel_area": self.pixel_area,
            "sharpness_laplacian": round(self.sharpness_laplacian, 2),
            "blur_score": round(self.blur_score, 4),
            "exposure_mean": round(self.exposure_mean, 2),
            "underexposed_ratio": round(self.underexposed_ratio, 4),
            "overexposed_ratio": round(self.overexposed_ratio, 4),
            "dynamic_range": round(self.dynamic_range, 2),
            "compression_blockiness": round(self.compression_blockiness, 4),
            "occlusion_proxy": round(self.occlusion_proxy, 4),
            "overall_score": round(self.overall_score, 4),
            "quality_tier": self.quality_tier,
            "can_resolve_category": self.can_resolve_category,
            "can_resolve_color": self.can_resolve_color,
            "can_resolve_small_marking": self.can_resolve_small_marking,
            "can_resolve_text": self.can_resolve_text,
            "limiting_factors": self.limiting_factors,
        }


def _blockiness_ratio(gray: np.ndarray) -> float:
    """Measure 8x8 block boundary discontinuities typical of heavy H.264/MJPEG compression."""
    h, w = gray.shape
    if h < 16 or w < 16:
        return 0.0
    g = gray.astype(np.float32)
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    bx = dx[:, 7::8]
    by = dy[7::8, :]
    mean_all = float(np.mean(dx) + np.mean(dy)) / 2.0 + 1e-5
    mean_bnd = float(np.mean(bx) + np.mean(by)) / 2.0
    ratio = max(0.0, (mean_bnd / mean_all) - 1.0)
    return float(min(1.0, ratio / 1.5))


def assess_observation_quality(
    crop_rgb: np.ndarray,
    *,
    bbox_clipped_to_edge: bool = False,
    overlap_with_other_boxes: float = 0.0,
) -> ObservationQuality:
    """Compute objective, deterministic CCTV quality metrics for an object crop."""
    if crop_rgb is None or crop_rgb.size == 0:
        return ObservationQuality(
            0, 0, 0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            "insufficient_detail", False, False, False, False, ["empty_crop"],
        )

    h, w = crop_rgb.shape[:2]
    area = int(h * w)
    min_dim = min(h, w)
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY) if crop_rgb.ndim == 3 else crop_rgb

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Empirical mapping for CCTV crops: lap_var >= 160 is crisp, <= 18 is severely blurred
    blur_score = float(np.clip(1.0 - (lap_var / 160.0), 0.0, 1.0))

    exposure_mean = float(np.mean(gray))
    under_ratio = float(np.mean(gray < 28))
    over_ratio = float(np.mean(gray > 238))
    p5, p95 = np.percentile(gray, [5, 95])
    dyn_range = float(p95 - p5)
    blockiness = _blockiness_ratio(gray)
    occlusion_proxy = float(np.clip(overlap_with_other_boxes + (0.25 if bbox_clipped_to_edge else 0.0), 0.0, 1.0))

    size_score = float(np.clip((min_dim - 16.0) / 112.0, 0.0, 1.0))
    sharp_score = 1.0 - blur_score
    exp_penalty = 0.0
    if exposure_mean < 35 or under_ratio > 0.65:
        exp_penalty += 0.35
    if exposure_mean > 225 or over_ratio > 0.55:
        exp_penalty += 0.35
    if dyn_range < 25:
        exp_penalty += 0.20
    exp_score = max(0.0, 1.0 - exp_penalty)

    overall = float(np.clip(
        0.35 * size_score + 0.30 * sharp_score + 0.20 * exp_score + 0.15 * (1.0 - max(blockiness, occlusion_proxy)),
        0.0,
        1.0,
    ))

    limiting: list[str] = []
    if min_dim < 24:
        limiting.append("very_small_pixel_size")
    elif min_dim < 48:
        limiting.append("small_pixel_size")
    if lap_var < 25.0:
        limiting.append("severe_blur")
    elif lap_var < 60.0:
        limiting.append("moderate_blur")
    if exposure_mean < 40 or under_ratio > 0.6:
        limiting.append("low_illumination")
    if exposure_mean > 220 or over_ratio > 0.5:
        limiting.append("overexposed_or_backlit")
    if blockiness > 0.35:
        limiting.append("compression_artifacts")
    if occlusion_proxy > 0.35:
        limiting.append("partial_occlusion")

    can_cat = min_dim >= 20 and overall >= 0.20
    can_color = min_dim >= 24 and exposure_mean >= 28 and exposure_mean <= 235 and dyn_range >= 18
    can_marking = min_dim >= 56 and lap_var >= 40.0 and overall >= 0.42
    can_text = min_dim >= 64 and lap_var >= 55.0 and dyn_range >= 30.0 and overall >= 0.48

    if overall >= 0.68 and min_dim >= 72:
        tier = "high"
    elif overall >= 0.45 and min_dim >= 40:
        tier = "medium"
    elif overall >= 0.24 and min_dim >= 20:
        tier = "low"
    else:
        tier = "insufficient_detail"

    return ObservationQuality(
        pixel_width=w,
        pixel_height=h,
        pixel_area=area,
        sharpness_laplacian=lap_var,
        blur_score=blur_score,
        exposure_mean=exposure_mean,
        underexposed_ratio=under_ratio,
        overexposed_ratio=over_ratio,
        dynamic_range=dyn_range,
        compression_blockiness=blockiness,
        occlusion_proxy=occlusion_proxy,
        overall_score=overall,
        quality_tier=tier,
        can_resolve_category=can_cat,
        can_resolve_color=can_color,
        can_resolve_small_marking=can_marking,
        can_resolve_text=can_text,
        limiting_factors=limiting,
    )


def enhance_for_ocr_forensic(crop_rgb: np.ndarray) -> np.ndarray:
    """Deterministic, non-generative contrast normalization (LAB CLAHE + mild unsharp mask).

    Strictly preserves original pixel evidence; never synthesizes characters or texture.
    """
    if crop_rgb is None or crop_rgb.size == 0:
        return crop_rgb
    lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    # Mild unsharp mask (deterministic linear filter)
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(rgb, 1.35, blurred, -0.35, 0)
    return sharpened
