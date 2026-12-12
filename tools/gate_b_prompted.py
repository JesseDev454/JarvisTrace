"""CPU-only development comparison independent of other desktop GPU users."""
import hashlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT/"models"
DEPENDENCIES = {
    "yoloe-11s-seg": ("mobileclip_blt.ts","a67804d1b0f07b8b9a20c1761ec0847f34660f5fa338ec70e8f3fce68ed95e54"),
    "yoloe-26s-seg": ("mobileclip2_b.ts","35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f"),
    "yolov8s-worldv2": ("clip/ViT-B-32.pt","40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"),
}


def main():
    name, *models = sys.argv[1:]
    if not name.isalnum() or not models:
        raise ValueError("Provide a fresh run ID and detector names")
    for mid in models:
        if mid in DEPENDENCIES:
            file, expected = DEPENDENCIES[mid]
            with (MODELS/file).open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
                    raise ValueError(file)
        elif mid not in ("grounding-dino-tiny","yolo11s-640","yolo11s-960","grounding-dino-tiny+sahi_640"):
            raise ValueError(mid)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", YOLO_AUTOINSTALL="false",
                      YOLO_OFFLINE="true", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("Cannot isolate the CPU comparison")
    torch.set_num_threads(4)
    import ultralytics.utils as utils
    utils.WEIGHTS_DIR = MODELS
    from ultralytics.nn import text_model
    text_model.WEIGHTS_DIR = MODELS
    import tools.rd_bench_detectors as bench
    bench.OUT_JSON=ROOT/"outputs"/"gateB"/(name+".json")
    if bench.OUT_JSON.exists():
        raise FileExistsError(name)
    os.chdir(MODELS)
    sys.argv = [sys.argv[0],"--only",*models]
    bench.main()
    import json
    results=json.loads(bench.OUT_JSON.read_text())["results"]
    if {r["model_id"] for r in results}!=set(models) or any("error" in r for r in results):
        raise RuntimeError("Incomplete benchmark")


if __name__=="__main__":
    main()
