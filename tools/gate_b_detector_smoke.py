"""Offline raw-output checks for the Gate B detector candidates. No retrieval changes."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, OmDetTurboConfig

from scripts.download_models import HF_MODELS
from tools.gate_b_cache_status import inspect_entry


def check(model_id, image, prompts):
    spec = next(m for m in HF_MODELS if m["model_id"] == model_id)
    cache = Path.home()/".cache/huggingface/hub"
    if not inspect_entry(spec, cache, Path("outputs/B4"))["verified"]:
        raise ValueError("Checkpoint does not match the verified download receipt")
    path = cache/("models--"+spec["repo_id"].replace("/", "--"))/"snapshots"/spec["revision"]
    local = dict(local_files_only=True, trust_remote_code=False)
    proc = AutoProcessor.from_pretrained(path, **local)
    options = {}
    if model_id == "omdet-turbo-swin-tiny":
        # The legacy config takes a remote lookup path when backbone_kwargs is populated.
        # Use the built-in compatibility defaults only when they exactly match the snapshot.
        raw = json.loads((path/"config.json").read_bytes())
        kwargs = raw.pop("backbone_kwargs")
        cfg = OmDetTurboConfig.from_dict(raw)
        if cfg.backbone_config.backbone != raw["backbone"] or any(
            getattr(cfg.backbone_config, k) != v for k, v in kwargs.items()
        ):
            raise ValueError("Backbone settings differ from the pinned config")
        options["config"] = cfg
    model, info = AutoModelForZeroShotObjectDetection.from_pretrained(
        path, **options, **local, output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Incompatible weights")
    model.eval()
    with Image.open(image) as source:
        args = proc(images=source.convert("RGB"), text=[prompts], return_tensors="pt")
    with torch.inference_mode():
        out = model(**args)
    boxes, scores = (("decoder_coord_logits", "decoder_class_logits")
                     if model_id == "omdet-turbo-swin-tiny" else ("pred_boxes", "logits"))
    if (out[boxes].shape[-1] != 4 or out[scores].shape[-1] != len(prompts)
            or out[boxes].shape[:2] != out[scores].shape[:2] or not out[boxes].numel()
            or not all(torch.isfinite(out[k]).all() for k in (boxes, scores))):
        raise ValueError("Missing or invalid detector output")
    return dict(model=model_id, revision=spec["revision"], device=str(model.device),
                boxes=list(out[boxes].shape), scores=list(out[scores].shape))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("omdet-turbo-swin-tiny", "owlv2-base-patch16-ensemble"))
    parser.add_argument("image", type=Path)
    parser.add_argument("prompts", nargs="+")
    args = parser.parse_args()
    print(json.dumps(check(args.model, args.image, args.prompts)))
