"""Evaluation metrics suite for retrieval, detection, OCR, attributes, tracking, and latency."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(x) for x in a]
    bx1, by1, bx2, by2 = [float(x) for x in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Mask shapes differ: {a.shape} vs {b.shape}")
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(inter) / float(union) if union > 0 else 0.0


def interval_overlaps(a_start: float, a_end: float, b_start: float, b_end: float, min_overlap: float = 0.001) -> bool:
    return (min(a_end, b_end) - max(a_start, b_start)) >= min_overlap


def levenshtein_distance(s1: str, s2: str) -> int:
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        curr = [i]
        for j, c2 in enumerate(s2, 1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def character_error_rate(predicted: str, ground_truth: str, *, case_insensitive: bool = True) -> float:
    p = " ".join(predicted.split())
    g = " ".join(ground_truth.split())
    if case_insensitive:
        p, g = p.lower(), g.lower()
    if not g:
        return 0.0 if not p else 1.0
    return levenshtein_distance(p, g) / float(len(g))


def latency_percentiles(values_ms: Sequence[float]) -> dict[str, float]:
    if not values_ms:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def bootstrap_ci(values: Sequence[float], *, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float] | None:
    if len(values) < 4:
        return None
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return round(lo, 4), round(hi, 4)


@dataclass
class RetrievalQueryEval:
    query_id: str
    query: str
    is_positive: bool
    relevant_ranks: list[int]  # 1-indexed ranks of relevant items in returned list
    returned_count: int
    accepted_count: int  # items above abstention/reliability threshold
    total_relevant: int = 1
    stratum: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.stratum is None:
            self.stratum = {}


def compute_retrieval_metrics(evals: Sequence[RetrievalQueryEval]) -> dict[str, Any]:
    positives = [e for e in evals if e.is_positive]
    negatives = [e for e in evals if not e.is_positive]

    p1_vals, p5_vals = [], []
    r1_vals, r5_vals, r10_vals = [], [], []
    mrr_vals, ap_vals = [], []

    for e in positives:
        rel_set = set(e.relevant_ranks)
        hit1 = 1.0 if 1 in rel_set else 0.0
        hits_top5 = sum(1 for r in rel_set if r <= 5)
        hit5 = 1.0 if hits_top5 > 0 else 0.0
        hit10 = 1.0 if any(r <= 10 for r in rel_set) else 0.0
        p1_vals.append(hit1)
        p5_vals.append(hits_top5 / float(min(5, max(1, e.accepted_count))) if e.accepted_count > 0 else 0.0)
        r1_vals.append(hit1)
        r5_vals.append(hit5)
        r10_vals.append(hit10)
        first_rank = min(rel_set) if rel_set else None
        mrr_vals.append(1.0 / float(first_rank) if first_rank else 0.0)
        # Average Precision
        if rel_set:
            sorted_ranks = sorted(rel_set)
            ap = sum((idx + 1) / float(r) for idx, r in enumerate(sorted_ranks)) / float(max(1, min(e.total_relevant, len(sorted_ranks))))
            ap_vals.append(min(1.0, ap))
        else:
            ap_vals.append(0.0)

    neg_fa_vals = [1.0 if e.accepted_count > 0 else 0.0 for e in negatives]

    def _mean(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    result: dict[str, Any] = {
        "positive_queries": len(positives),
        "negative_queries": len(negatives),
        "precision_at_1": _mean(p1_vals),
        "precision_at_5": _mean(p5_vals),
        "recall_at_1": _mean(r1_vals),
        "recall_at_5": _mean(r5_vals),
        "recall_at_10": _mean(r10_vals),
        "mrr": _mean(mrr_vals),
        "map": _mean(ap_vals),
        "negative_query_far": _mean(neg_fa_vals),
        "negative_false_accepts": int(sum(neg_fa_vals)),
        "recall_at_5_ci95": bootstrap_ci(r5_vals),
        "negative_far_ci95": bootstrap_ci(neg_fa_vals),
    }

    # Stratified breakdown
    strata_keys = sorted({k for e in evals for k in e.stratum.keys()})
    by_stratum: dict[str, dict[str, Any]] = {}
    for sk in strata_keys:
        buckets: dict[str, list[RetrievalQueryEval]] = {}
        for e in evals:
            val = e.stratum.get(sk, "unspecified")
            buckets.setdefault(val, []).append(e)
        by_stratum[sk] = {}
        for bval, items in sorted(buckets.items()):
            pos_b = [x for x in items if x.is_positive]
            neg_b = [x for x in items if not x.is_positive]
            by_stratum[sk][bval] = {
                "positives": len(pos_b),
                "negatives": len(neg_b),
                "recall_at_1": round(sum(1 for x in pos_b if 1 in x.relevant_ranks) / len(pos_b), 4) if pos_b else None,
                "recall_at_5": round(sum(1 for x in pos_b if any(r <= 5 for r in x.relevant_ranks)) / len(pos_b), 4) if pos_b else None,
                "negative_far": round(sum(1 for x in neg_b if x.accepted_count > 0) / len(neg_b), 4) if neg_b else None,
            }
    result["by_stratum"] = by_stratum
    return result


def compute_detection_metrics(
    predictions: Sequence[dict[str, Any]],
    ground_truths: Sequence[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
    match_labels: bool = True,
) -> dict[str, Any]:
    """Compute detection precision, recall, F1, mean IoU, AP@50, and pixel-size stratified recall."""
    gt_by_image: dict[str, list[dict[str, Any]]] = {}
    for gt in ground_truths:
        gt_by_image.setdefault(gt["image_id"], []).append(dict(gt, _matched=False))

    sorted_preds = sorted(predictions, key=lambda p: -float(p["confidence"]))
    tp_flags: list[int] = []
    fp_flags: list[int] = []
    matched_ious: list[float] = []

    for pred in sorted_preds:
        candidates = gt_by_image.get(pred["image_id"], [])
        best_iou = 0.0
        best_gt = None
        pred_lbl = str(pred.get("label", "")).strip().lower()
        for gt in candidates:
            if gt["_matched"]:
                continue
            gt_lbl = str(gt.get("label", "")).strip().lower()
            aliases = {gt_lbl} | {str(a).strip().lower() for a in gt.get("aliases", [])}
            if match_labels and pred_lbl not in aliases and not any(a in pred_lbl or pred_lbl in a for a in aliases if a):
                continue
            iou = bbox_iou(pred["bbox_xyxy"], gt["bbox_xyxy"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt = gt
        if best_gt is not None:
            best_gt["_matched"] = True
            tp_flags.append(1)
            fp_flags.append(0)
            matched_ious.append(best_iou)
        else:
            tp_flags.append(0)
            fp_flags.append(1)

    total_gt = len(ground_truths)
    tp_cum = np.cumsum(tp_flags) if tp_flags else np.array([], dtype=np.float64)
    fp_cum = np.cumsum(fp_flags) if fp_flags else np.array([], dtype=np.float64)
    tp = int(tp_cum[-1]) if tp_cum.size else 0
    fp = int(fp_cum[-1]) if fp_cum.size else 0
    fn = max(0, total_gt - tp)

    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(total_gt) if total_gt > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Continuous AP
    ap = 0.0
    if total_gt > 0 and tp_cum.size > 0:
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(1.0, tp_cum + fp_cum)
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    # Stratified recall by GT pixel size
    size_buckets = {"tiny_<32px": [0, 0], "small_32_64px": [0, 0], "medium_64_128px": [0, 0], "large_>128px": [0, 0]}
    for gts in gt_by_image.values():
        for gt in gts:
            x1, y1, x2, y2 = gt["bbox_xyxy"]
            side = math.sqrt(max(0.0, (x2 - x1) * (y2 - y1)))
            b = "tiny_<32px" if side < 32 else "small_32_64px" if side < 64 else "medium_64_128px" if side < 128 else "large_>128px"
            size_buckets[b][1] += 1
            if gt["_matched"]:
                size_buckets[b][0] += 1

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_gt": total_gt,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ap50": round(ap, 4),
        "mean_matched_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
        "recall_by_size": {
            k: {"matched": v[0], "total": v[1], "recall": round(v[0] / v[1], 4) if v[1] > 0 else None}
            for k, v in size_buckets.items()
        },
    }
