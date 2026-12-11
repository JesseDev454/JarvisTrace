from tools import rd_bench_detectors as b
import json
images,gts=b._load_controlled_eval_frames()
real=b._load_real_cctv_probe_frames()
results=[]
for name,model,meta in b._build_candidates():
    if name.startswith(("yoloe","yolov8s-world")):
        model.open_vocab=False
        results.append(b.benchmark_detector(name,model,dict(meta,open_vocab=False,mode="checkpoint default vocabulary, no text prompts"),images,gts,real))
        (b.ROOT/"outputs/gateB/fixed_vocab.json").write_text(json.dumps(results,indent=2))
