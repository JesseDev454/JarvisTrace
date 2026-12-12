"""Only launch the paired R9 reranker on a quiet, sufficiently free GPU."""
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


def baseline():
    samples = []
    for _ in range(10):
        output = subprocess.check_output(["nvidia-smi","-i","0",
            "--query-gpu=memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
        free, busy = map(int,output.split(","))
        samples.append(dict(free_mib=free, busy_pct=busy))
        time.sleep(1)
    return samples


if __name__=="__main__":
    name = sys.argv[1]
    if not name.isalnum():
        raise ValueError("Use an unused alphanumeric run ID")
    base = Path("outputs/gateB")
    path = base/name
    path.mkdir(exist_ok=False)
    for reserve in ((256,768) if "--reverse" in sys.argv[2:] else (768,256)):
        samples = baseline()
        (path/f"{reserve}.json").write_text(json.dumps(samples))
        # Same starting envelope for BOTH, including CLIP and the larger reserve.
        mixed = "--mixed" in sys.argv[2:]
        if min(s["free_mib"] for s in samples)<5868 or (not mixed and max(s["busy_pct"] for s in samples)>10):
            raise SystemExit("Shared GPU or insufficient free memory. Pair incomplete.")
        trial = name+str(reserve)
        subprocess.run([sys.executable,"-u","tools/gate_b_replay.py",str(reserve),trial,"--require-gpu"],check=True,timeout=900)
        rows=json.loads((base/trial/"summary.json").read_text())["rows"]
        if len(rows)!=13 or any(not r["reranker"].startswith("cuda") for r in rows):
            raise SystemExit("Incomplete GPU run")
        print(reserve,rows[0]["ms"],statistics.median(r["ms"] for r in rows[1:]))
