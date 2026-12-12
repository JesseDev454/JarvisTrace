"""Offline Gate B progress check for this eight-checkpoint batch.

Read open partial files for live byte counts on Windows. Never treat byte counts,
config-only reports or a successful downloader exit as weight verification.
"""
import hashlib
import json
from pathlib import Path
import re

from scripts.download_models import HF_MODELS
from tools.gate_b_acquire import IDS


def inspect_entry(entry, cache, reports):
    model = entry["model_id"]
    revision = entry["revision"]
    directory = cache/("models--"+entry["repo_id"].replace("/", "--"))/"snapshots"/revision
    report = reports/(model+".json")
    data = json.loads(report.read_text()) if report.is_file() else {}
    path = directory/"model.safetensors"
    partial = directory/"model.safetensors.gateb.part"
    info = dict(model=model, revision=revision, verified=False, bytes=0)
    if not path.is_file():
        if partial.is_file():
            with partial.open("rb") as stream:
                info["bytes"] = stream.seek(0, 2)
        return {**info, "state": "partial" if info["bytes"] else "missing",
                "last_report_error": data.get("error")}
    info["bytes"] = path.stat().st_size
    if (data.get("revision") != revision or data.get("error")
            or not {"config.json", "model.safetensors"}.issubset(data)):
        return {**info, "state": "needs verified receipt"}
    for name, digest in data.items():
        if name == "revision":
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not (directory/name).is_file():
            return {**info, "state": "missing asset"}
        with (directory/name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                return {**info, "state": "digest mismatch"}
    return {**info, "state": "matches pinned download receipt", "verified": True}


if __name__ == "__main__":
    reports = Path("outputs/B4")
    cache = Path.home()/".cache/huggingface/hub"
    rows = [inspect_entry(e, cache, reports) for e in HF_MODELS if e["model_id"] in IDS]
    count = sum(row["verified"] for row in rows)
    print(json.dumps(dict(checkpoints=rows, verified=count, bytes=sum(r["bytes"] for r in rows)), indent=2))
    raise SystemExit(0 if count == len(IDS) == len(rows) else 1)
