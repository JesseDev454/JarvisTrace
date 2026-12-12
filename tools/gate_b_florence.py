"""Isolated CPU smoke test for the original Microsoft Florence-2-base weights."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from safetensors.torch import load_file
import torch
from transformers import AutoImageProcessor, AutoTokenizer, Florence2Config, Florence2ForConditionalGeneration

REVISION = "5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac"
SHA = "03075d2d2d2bbd3e180b9ba0afae4aa8563226e2d32911656966e05b2f2ee060"


def native_weights(weights):
    """Translate original module names, keeping the original vocabulary and tied weights."""
    state = {}
    for key, value in weights.items():
        if key == "language_model.final_logits_bias":
            if torch.count_nonzero(value).item():
                raise ValueError("A nonzero logits bias requires explicit support")
            continue
        if key.startswith("vision_tower."):
            if key.startswith("vision_tower.convs."):
                key = key.replace(".proj.", ".conv.")
            key = key.replace(".fn.dw.", ".").replace(".fn.net.", ".").replace(".fn.", ".")
            key = key.replace(".window_attn.norm.", ".norm1.").replace(".channel_attn.norm.", ".norm1.")
            key = key.replace(".ffn.norm.", ".norm2.")
        elif key.startswith("language_model.model."):
            key = key.replace("language_model.model.", "language_model.", 1)
        else:
            if key == "image_projection":
                key = "image_projection.weight"
                value = value.t()
            key = "multi_modal_projector." + key.replace("image_pos_embed.", "image_position_embed.")
        if "model."+key in state:
            raise ValueError("Duplicate tensor mapping")
        state["model."+key] = value
    for key in ("model.language_model.encoder.embed_tokens.weight",
                "model.language_model.decoder.embed_tokens.weight", "lm_head.weight"):
        state[key] = state["model.language_model.shared.weight"]
    return state


@torch.inference_mode()
def caption(image):
    path = Path.home()/".cache/huggingface/hub/models--microsoft--Florence-2-base/snapshots"/REVISION
    checkpoint = path/"model.safetensors"
    with checkpoint.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected checkpoint")
    cfg = Florence2Config.from_pretrained(path, local_files_only=True)
    model = Florence2ForConditionalGeneration(cfg).eval()
    model.load_state_dict(native_weights(load_file(checkpoint)), strict=True)
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    with Image.open(image) as source:
        pixels = processor(images=source.convert("RGB"), return_tensors="pt").pixel_values
    # The original tokenizer has no image placeholder. Feed actual vision embeddings first.
    visual = model.get_image_features(pixels).pooler_output
    tokens = tokenizer("What does the image describe?", return_tensors="pt").input_ids
    text = model.get_input_embeddings()(tokens)
    inputs = torch.cat((visual, text), dim=1)
    encoded = model.model.language_model.encoder(inputs_embeds=inputs, return_dict=True)
    if not torch.isfinite(encoded.last_hidden_state).all():
        raise ValueError("Nonfinite encoder output")
    out = model.generate(encoder_outputs=encoded, max_new_tokens=40, do_sample=False)
    result = tokenizer.decode(out[0], skip_special_tokens=True).strip()
    if not result:
        raise ValueError("No caption")
    return dict(revision=REVISION, device=str(model.device), image_tokens=visual.shape[1], caption=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    print(json.dumps(caption(parser.parse_args().image)))
