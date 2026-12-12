"""CPU-only local vision forward checks. No ranking, deployment or model selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.gate_b_cache_status import HF_MODELS, IDS, inspect_entry


def check(name, frame):
    spec = next(e for e in HF_MODELS if e["model_id"] == name and name in IDS)
    cache = Path.home()/".cache/huggingface/hub"
    row = inspect_entry(spec, cache, Path("outputs/B4"))
    if not row["verified"]:
        raise ValueError(row["state"])
    os.environ["HF_HUB_OFFLINE"] = "1"
    from PIL import Image
    import torch
    from transformers import AutoProcessor, AutoModel, Qwen3VLForConditionalGeneration

    torch.set_num_threads(3)
    root = cache/("models--"+spec["repo_id"].replace("/", "--"))/"snapshots"/spec["revision"]
    options = dict(local_files_only=True, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(root, **options)
    qwen = name.startswith("qwen3")
    cls = Qwen3VLForConditionalGeneration if qwen else AutoModel
    model, info = cls.from_pretrained(root, **options, dtype=torch.float32, output_loading_info=True)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"{key} {info[key]}")
    model.eval()
    with Image.open(frame) as src:
        image = src.convert("RGB")
    with torch.inference_mode():
        if qwen:
            # Exercise the actual joint visual/text backbone, without assuming a
            # production reranking prompt or a calibrated decision threshold.
            chat = [{"role": "user", "content": [{"type": "image"},
                     {"type": "text", "text": "Is a backpack visible?"}]}]
            prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            inputs = processor(images=image, text=[prompt], return_tensors="pt")
            if "embedding" in name:
                tensor = model.model(**inputs).last_hidden_state[:, -1, :]
                kind = "final token hidden state"
            else:
                tensor = model(**inputs, logits_to_keep=1).logits[:, -1, :]
                kind = "next token logits"
        else:
            inputs = processor(images=image, text=["backpack", "suitcase"],
                               padding="max_length", return_tensors="pt")
            tensor = model(**inputs).logits_per_image
            kind = "image to text logits"
        if ("pixel_values" not in inputs or tensor.ndim != 2 or tensor.shape[0] != 1
                or tensor.shape[1] < 2 or not torch.isfinite(tensor).all()
                or tensor.abs().max() == 0):
            raise ValueError("Invalid joint inference")
    return dict(model=name, revision=spec["revision"], frame_sha256=hashlib.sha256(frame.read_bytes()).hexdigest(),
                device=str(model.device), kind=kind, shape=list(tensor.shape), finite=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=sorted(x for x in IDS if x.startswith(("siglip2", "qwen3"))))
    parser.add_argument("frame", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.model, args.frame)))
