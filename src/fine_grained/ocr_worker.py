"""Isolated OCR worker script supporting PaddleOCR and RapidOCR (PP-OCRv4 ONNX)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any


def _run_paddleocr(items: list[dict[str, str]]) -> list[dict[str, Any]]:
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(use_textline_orientation=True, lang="en")
    results = []
    for item in items:
        spans = []
        raw = ocr.predict(item["path"]) if hasattr(ocr, "predict") else ocr.ocr(item["path"], cls=True)
        # Handle both PaddleOCR 3.x dict output and 2.x nested list output
        if isinstance(raw, list):
            for page in raw:
                if isinstance(page, dict):
                    texts = page.get("rec_texts", [])
                    scores = page.get("rec_scores", [])
                    polys = page.get("dt_polys", page.get("rec_polys", []))
                    for i, txt in enumerate(texts):
                        sc = float(scores[i]) if i < len(scores) else 0.0
                        poly = polys[i] if i < len(polys) else [[0, 0], [1, 0], [1, 1], [0, 1]]
                        xs = [float(p[0]) for p in poly]
                        ys = [float(p[1]) for p in poly]
                        spans.append({
                            "text": str(txt),
                            "confidence": sc,
                            "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
                        })
                elif isinstance(page, list):
                    for line in page:
                        if isinstance(line, (list, tuple)) and len(line) >= 2:
                            poly, (txt, sc) = line[0], line[1]
                            xs = [float(p[0]) for p in poly]
                            ys = [float(p[1]) for p in poly]
                            spans.append({
                                "text": str(txt),
                                "confidence": float(sc),
                                "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
                            })
        results.append({"id": item["id"], "variant": item["variant"], "spans": spans})
    return results


def _run_rapidocr(items: list[dict[str, str]]) -> list[dict[str, Any]]:
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()
    results = []
    for item in items:
        spans = []
        res, _ = engine(item["path"])
        if res:
            for row in res:
                poly, txt, sc = row[0], row[1], float(row[2])
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                spans.append({
                    "text": str(txt),
                    "confidence": sc,
                    "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
                })
        results.append({"id": item["id"], "variant": item["variant"], "spans": spans})
    return results


def main() -> int:
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    items = json.loads(in_path.read_text(encoding="utf-8"))
    backend = "rapidocr_ppocrv4"
    try:
        results = _run_rapidocr(items)
    except Exception:
        backend = "paddleocr"
        results = _run_paddleocr(items)
    out_path.write_text(json.dumps({"backend": backend, "results": results}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
