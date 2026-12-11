"""Reproducible model acquisition and registry builder for JARVIS Trace R&D (Milestone R1).

Downloads verified official model checkpoints at pinned revisions, computes SHA-256
digests for local weight files, audits license metadata, and writes docs/rd/MODEL_REGISTRY.json.
Gated models requiring manual human authorization are recorded explicitly without bypassing.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REGISTRY_PATH = ROOT / "docs" / "rd" / "MODEL_REGISTRY.json"

BASELINE_WEIGHTS = {
    "yolo11n.pt": Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval\scene-search-prototype\yolo11n.pt"),
    "yolo11m.pt": Path(r"C:\Users\hp\Documents\group8-visual-asset-retrieval\yolo11m.pt"),
}

HF_MODELS: list[dict[str, Any]] = [
    {
        "model_id": "grounding-dino-tiny",
        "repo_id": "IDEA-Research/grounding-dino-tiny",
        "revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        "category": "open_vocab_detection",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Text-conditioned open-vocabulary object detection & region grounding",
    },
    {
        "model_id": "owlv2-base-patch16-ensemble",
        "repo_id": "google/owlv2-base-patch16-ensemble",
        "revision": "cfd3195ba4ea9592eec887ded089f4c08eff231d",
        "category": "open_vocab_detection",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Open-vocabulary detection for uncommon portable objects & small-object tiles",
    },
    {
        "model_id": "omdet-turbo-swin-tiny",
        "repo_id": "omlab/omdet-turbo-swin-tiny-hf",
        "revision": "0baefcd002897ce30b1f5e840591fe0e7b99d3fb",
        "category": "open_vocab_detection",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Real-time open-vocabulary detector candidate",
    },
    {
        "model_id": "openclip-vit-b-32-laion2b",
        "repo_id": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "revision": "1a25a446712ba5ee05982a381eed697ef9b435cf",
        "category": "semantic_embedding",
        "license_code": "MIT",
        "license_weights": "MIT",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Baseline 512-d text-image semantic embedding model",
    },
    {
        "model_id": "openclip-vit-l-14-laion2b",
        "repo_id": "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
        "revision": "1627032197142fbe2a7cfec626f4ced3ae60d07a",
        "category": "semantic_embedding",
        "license_code": "MIT",
        "license_weights": "MIT",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Higher-capacity 768-d OpenCLIP text-image embedding candidate",
    },
    {
        "model_id": "siglip2-base-patch16-384",
        "repo_id": "google/siglip2-base-patch16-384",
        "revision": "f775b65a79762255128c981547af89addcfe0f88",
        "category": "semantic_embedding",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Sigmoid-calibrated fine-grained semantic embedding at 384px",
    },
    {
        "model_id": "siglip2-base-patch16-512",
        "repo_id": "google/siglip2-base-patch16-512",
        "revision": "a89f5c5093f902bf39d3cd4d81d2c09867f0724b",
        "category": "semantic_embedding",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "High-resolution 512px sigmoid-calibrated fine-grained semantic embedding",
    },
    {
        "model_id": "qwen3-vl-embedding-2b",
        "repo_id": "Qwen/Qwen3-VL-Embedding-2B",
        "revision": "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
        "category": "semantic_embedding",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Multimodal instruction-aware VLM embedding model (2B)",
    },
    {
        "model_id": "qwen3-vl-reranker-2b",
        "repo_id": "Qwen/Qwen3-VL-Reranker-2B",
        "revision": "4bd860ac4f15ad1897a214615cccc700f8f71818",
        "category": "semantic_reranker",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Query-conditioned cross-modal reranker with calibrated yes/no relevance logits",
    },
    {
        "model_id": "qwen3-vl-2b-instruct",
        "repo_id": "Qwen/Qwen3-VL-2B-Instruct",
        "revision": "89644892e4d85e24eaac8bacfd4f463576704203",
        "category": "visual_understanding",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Structured fine-grained attribute extraction, sticker/logo inspection & visual reasoning",
    },
    {
        "model_id": "florence-2-base",
        "repo_id": "microsoft/Florence-2-base",
        "revision": "5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac",
        "category": "visual_understanding",
        "license_code": "MIT",
        "license_weights": "MIT",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Lightweight region captioning, dense OD & attribute grounding candidate",
    },
    {
        "model_id": "dinov2-small",
        "repo_id": "facebook/dinov2-small",
        "revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
        "category": "appearance_embedding",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Instance-level visual appearance embedding for reference-image and track re-association",
    },
    {
        "model_id": "dinov3-vits16",
        "repo_id": "facebook/dinov3-vits16-pretrain-lvd1689m",
        "revision": "114c1379950215c8b35dfcd4e90a5c251dde0d32",
        "category": "appearance_embedding",
        "license_code": "Meta DINOv3 Custom License",
        "license_weights": "Meta DINOv3 Custom License",
        "commercial_status": "requires_human_access_and_license_review",
        "gated": True,
        "trust_remote_code": False,
        "purpose": "Next-generation self-supervised visual appearance embedding (gated on HF)",
    },
    {
        "model_id": "sam2.1-hiera-tiny",
        "repo_id": "facebook/sam2.1-hiera-tiny",
        "revision": "de431c4043854a71d8101e17995dfe596bf101a5",
        "category": "segmentation",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "commercial_status": "permitted",
        "trust_remote_code": False,
        "purpose": "Promptable object mask segmentation for spatial overlap & background-free crop extraction",
    },
    {
        "model_id": "sam3",
        "repo_id": "facebook/sam3",
        "revision": "3c879f39826c281e95690f02c7821c4de09afae7",
        "category": "segmentation",
        "license_code": "Meta SAM 3 Custom License",
        "license_weights": "Meta SAM 3 Custom License",
        "commercial_status": "requires_human_access_and_license_review",
        "gated": True,
        "trust_remote_code": False,
        "purpose": "Concept-promptable segmentation model (gated on HF)",
    },
]

ULTRALYTICS_MODELS: list[dict[str, Any]] = [
    {
        "model_id": "yolo11n",
        "filename": "yolo11n.pt",
        "category": "closed_vocab_detection",
        "license_code": "AGPL-3.0 (Ultralytics)",
        "license_weights": "AGPL-3.0 / Ultralytics Enterprise License required for closed-source commercial",
        "commercial_status": "agpl_or_enterprise_license_required",
        "purpose": "Existing baseline fast routine detector (COCO 80 classes)",
    },
    {
        "model_id": "yolo11s",
        "filename": "yolo11s.pt",
        "category": "closed_vocab_detection",
        "license_code": "AGPL-3.0 (Ultralytics)",
        "license_weights": "AGPL-3.0 / Ultralytics Enterprise License required for closed-source commercial",
        "commercial_status": "agpl_or_enterprise_license_required",
        "purpose": "Higher-recall routine COCO portable-object detector",
    },
    {
        "model_id": "yolo11m",
        "filename": "yolo11m.pt",
        "category": "closed_vocab_detection",
        "license_code": "AGPL-3.0 (Ultralytics)",
        "license_weights": "AGPL-3.0 / Ultralytics Enterprise License required for closed-source commercial",
        "commercial_status": "agpl_or_enterprise_license_required",
        "purpose": "Medium routine detector benchmark candidate",
    },
    {
        "model_id": "yoloe-11s-seg",
        "filename": "yoloe-11s-seg.pt",
        "category": "open_vocab_detection",
        "license_code": "AGPL-3.0 (Ultralytics) / Apache-2.0 upstream YOLOE",
        "license_weights": "AGPL-3.0 via Ultralytics runtime (Apache-2.0 upstream THU-MIG/yoloe weights)",
        "commercial_status": "agpl_via_ultralytics_or_upstream_apache2",
        "purpose": "Real-time promptable open-vocabulary detection + instance segmentation (YOLOE-11 Small)",
    },
    {
        "model_id": "yoloe-26s-seg",
        "filename": "yoloe-26s-seg.pt",
        "category": "open_vocab_detection",
        "license_code": "AGPL-3.0 (Ultralytics)",
        "license_weights": "AGPL-3.0 / Ultralytics Enterprise License required for closed-source commercial",
        "commercial_status": "agpl_or_enterprise_license_required",
        "purpose": "Next-generation promptable open-vocabulary detection + segmentation (YOLOE-26 Small)",
    },
    {
        "model_id": "yolov8s-worldv2",
        "filename": "yolov8s-worldv2.pt",
        "category": "open_vocab_detection",
        "license_code": "AGPL-3.0 (Ultralytics) / GPL-3.0 upstream YOLO-World",
        "license_weights": "GPL-3.0 / AGPL-3.0 (research benchmark candidate; copyleft restriction)",
        "commercial_status": "copyleft_research_candidate",
        "purpose": "Open-vocabulary real-time YOLO-World small detector candidate",
    },
    {
        "model_id": "sam2.1-t-ultralytics",
        "filename": "sam2.1_t.pt",
        "category": "segmentation",
        "license_code": "AGPL-3.0 wrapper / Apache-2.0 Meta SAM 2.1 weights",
        "license_weights": "Apache-2.0 (Meta SAM 2.1)",
        "commercial_status": "weights_apache2_use_transformers_for_commercial",
        "purpose": "SAM 2.1 Tiny checkpoint for rapid box-prompted mask extraction",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def hash_hf_snapshot(snapshot_dir: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for p in sorted(snapshot_dir.rglob("*")):
        if p.is_file() and p.suffix in {".safetensors", ".bin", ".pt", ".onnx", ".json"}:
            rel = str(p.relative_to(snapshot_dir)).replace("\\", "/")
            if p.suffix in {".safetensors", ".bin", ".pt", ".onnx"} or p.name in {"config.json", "preprocessor_config.json"}:
                digests[rel] = sha256_file(p)
    return digests


def acquire_ultralytics(entry: dict[str, Any], skip_download: bool = False) -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / entry["filename"]
    rec = dict(entry)
    rec["source"] = f"https://github.com/ultralytics/assets/releases (ultralytics {entry['filename']})"
    rec["download_location"] = str(target)

    if not target.exists():
        baseline = BASELINE_WEIGHTS.get(entry["filename"])
        if baseline and baseline.exists():
            shutil.copy2(baseline, target)
        elif not skip_download:
            from ultralytics.utils.downloads import attempt_download_asset
            downloaded = Path(attempt_download_asset(str(target)))
            if downloaded.resolve() != target.resolve() and downloaded.exists():
                shutil.copy2(downloaded, target)

    if target.exists():
        rec["status"] = "installed"
        rec["size_bytes"] = target.stat().st_size
        rec["checkpoint_hashes"] = {entry["filename"]: sha256_file(target)}
        rec["offline_ready"] = True
    else:
        rec["status"] = "not_downloaded"
        rec["offline_ready"] = False
    return rec


def _find_verified_local_hf_snapshot(repo_id: str, revision: str) -> Path | None:
    """Locate an already-cached local HF snapshot directory with valid >1 MB weight files."""
    cache_root = Path(
        os.environ.get("HF_HUB_CACHE")
        or (Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    )
    snap = cache_root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
    if not snap.is_dir():
        return None
    has_weights = any(
        f.is_file() and f.suffix in {".safetensors", ".bin", ".pt", ".onnx"} and f.stat().st_size > 1_000_000
        for f in snap.rglob("*")
    )
    return snap if (has_weights and (snap / "config.json").is_file()) else None


def acquire_hf(entry: dict[str, Any], skip_download: bool = False) -> dict[str, Any]:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    rec = dict(entry)
    rec["source"] = f"https://huggingface.co/{entry['repo_id']}"
    if entry.get("gated"):
        try:
            snap = _find_verified_local_hf_snapshot(entry["repo_id"], entry["revision"]) or Path(
                snapshot_download(
                    repo_id=entry["repo_id"],
                    revision=entry["revision"],
                    local_files_only=True,
                )
            )
            rec["status"] = "installed"
            rec["download_location"] = str(snap)
            rec["checkpoint_hashes"] = hash_hf_snapshot(snap)
            rec["offline_ready"] = True
            return rec
        except Exception:
            rec["status"] = "blocked_gated_access"
            rec["offline_ready"] = False
            rec["known_failures"] = (
                "Gated HuggingFace repository requiring manual human license agreement and HF token."
            )
            return rec

    try:
        allow_patterns = None
        ignore_patterns = [
            "*.msgpack", "*.h5", "*.ot", "flax_model*", "tf_model*", "rust_model*",
            "pytorch_model.bin", "sam2.1_hiera_tiny.pt",
        ]
        local_snap = _find_verified_local_hf_snapshot(entry["repo_id"], entry["revision"])
        if local_snap is not None:
            snap = local_snap
        else:
            snap = Path(
                snapshot_download(
                    repo_id=entry["repo_id"],
                    revision=entry["revision"],
                    local_files_only=skip_download,
                    ignore_patterns=ignore_patterns,
                    allow_patterns=allow_patterns,
                )
            )
        size_bytes = sum(f.stat().st_size for f in snap.rglob("*") if f.is_file())
        has_weights = any(
            f.is_file() and f.suffix in {".safetensors", ".bin", ".pt", ".onnx"} and f.stat().st_size > 1_000_000
            for f in snap.rglob("*")
        )
        if not has_weights:
            rec["status"] = "incomplete_no_weights"
            rec["download_location"] = str(snap)
            rec["size_bytes"] = size_bytes
            rec["offline_ready"] = False
            rec["known_failures"] = "Snapshot directory exists but contains no valid >1MB weight blobs."
            return rec
        rec["status"] = "installed"
        rec["download_location"] = str(snap)
        rec["size_bytes"] = size_bytes
        rec["checkpoint_hashes"] = hash_hf_snapshot(snap)
        rec["offline_ready"] = True
    except (GatedRepoError, HfHubHTTPError) as exc:
        rec["status"] = "blocked_or_http_error"
        rec["offline_ready"] = False
        rec["known_failures"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        rec["status"] = "failed"
        rec["offline_ready"] = False
        rec["known_failures"] = f"{type(exc).__name__}: {exc}"
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="Subset of model_id values to acquire")
    parser.add_argument("--skip-download", action="store_true", help="Only inspect already-local models")
    args = parser.parse_args()

    only = set(args.only) if args.only else None
    existing_by_id: dict[str, dict[str, Any]] = {}
    if REGISTRY_PATH.exists():
        try:
            prev = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            for item in prev.get("models", []):
                existing_by_id[item["model_id"]] = item
        except Exception:
            pass

    results: list[dict[str, Any]] = []
    for entry in ULTRALYTICS_MODELS:
        if only and entry["model_id"] not in only:
            if entry["model_id"] in existing_by_id:
                results.append(existing_by_id[entry["model_id"]])
            continue
        print(f"[Ultralytics] Acquiring {entry['model_id']} ({entry['filename']})...", flush=True)
        rec = acquire_ultralytics(entry, skip_download=args.skip_download)
        print(f"  -> {rec['status']} ({rec.get('size_bytes', 0)/1024/1024:.1f} MB)", flush=True)
        results.append(rec)

    for entry in HF_MODELS:
        if only and entry["model_id"] not in only:
            if entry["model_id"] in existing_by_id:
                results.append(existing_by_id[entry["model_id"]])
            continue
        print(f"[HuggingFace] Acquiring {entry['model_id']} ({entry['repo_id']}@{entry['revision'][:10]})...", flush=True)
        rec = acquire_hf(entry, skip_download=args.skip_download)
        print(f"  -> {rec['status']} ({rec.get('size_bytes', 0)/1024/1024:.1f} MB)", flush=True)
        results.append(rec)

    # Also register locally verified non-HF models (RapidOCR PP-OCRv4 ONNX & LightGlue+ALIKED)
    if not only or "rapidocr-ppocrv4-onnx" in only:
        try:
            import rapidocr_onnxruntime  # type: ignore
            ro_dir = Path(rapidocr_onnxruntime.__file__).parent / "models"
            onnx_files = sorted(ro_dir.glob("*.onnx"))
            results.append({
                "model_id": "rapidocr-ppocrv4-onnx",
                "source": "https://github.com/PaddlePaddle/PaddleOCR (via rapidocr-onnxruntime==1.4.4)",
                "revision": "PP-OCRv4 (rapidocr-onnxruntime 1.4.4)",
                "category": "ocr",
                "license_code": "Apache-2.0",
                "license_weights": "Apache-2.0",
                "commercial_status": "permitted",
                "purpose": "CPU/ONNX official PP-OCRv4 text detection and recognition",
                "download_location": str(ro_dir),
                "size_bytes": sum(f.stat().st_size for f in onnx_files),
                "checkpoint_hashes": {f.name: sha256_file(f) for f in onnx_files},
                "status": "installed" if onnx_files else "not_downloaded",
                "offline_ready": bool(onnx_files),
            })
        except Exception as exc:
            results.append({"model_id": "rapidocr-ppocrv4-onnx", "status": "failed", "known_failures": str(exc)})

    if not only or "lightglue-aliked" in only:
        try:
            import torch
            th_dir = Path(torch.hub.get_dir()) / "checkpoints"
            lg_files = [th_dir / "aliked-n16.pth", th_dir / "aliked_lightglue_v0-1_arxiv.pth"]
            present = [f for f in lg_files if f.exists()]
            results.append({
                "model_id": "lightglue-aliked",
                "source": "https://github.com/cvg/LightGlue",
                "revision": "5a650c44 (aliked-n16 + aliked_lightglue_v0-1_arxiv)",
                "category": "local_feature_matching",
                "license_code": "Apache-2.0 (LightGlue) / BSD-3-Clause (ALIKED)",
                "license_weights": "Apache-2.0 / BSD-3-Clause",
                "commercial_status": "permitted",
                "purpose": "Learned keypoint + transformer geometric local feature matching for instance verification",
                "download_location": str(th_dir),
                "size_bytes": sum(f.stat().st_size for f in present),
                "checkpoint_hashes": {f.name: sha256_file(f) for f in present},
                "status": "installed" if len(present) == 2 else "incomplete",
                "offline_ready": len(present) == 2,
            })
        except Exception as exc:
            results.append({"model_id": "lightglue-aliked", "status": "failed", "known_failures": str(exc)})

    payload = {
        "schema_version": "jarvistrace-model-registry-v1",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_executable": sys.executable,
        "models": results,
    }
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(results)} model records to {REGISTRY_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
