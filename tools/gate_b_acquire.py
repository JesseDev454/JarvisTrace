"""Resume the eight pinned Gate B candidates with verified byte ranges and digest checks."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import httpx
from filelock import FileLock

from scripts.download_models import HF_MODELS

IDS = {
    "owlv2-base-patch16-ensemble", "omdet-turbo-swin-tiny", "siglip2-base-patch16-384",
    "siglip2-base-patch16-512", "florence-2-base", "qwen3-vl-embedding-2b",
    "qwen3-vl-reranker-2b", "sam2.1-hiera-tiny",
}


def transfer(client, url, dest, meta):
    size = meta["size"]
    part = dest.with_suffix(dest.suffix + ".gateb.part")
    if not dest.exists():
        if part.is_symlink():
            raise ValueError("unexpected partial symlink")
        start = part.stat().st_size if part.exists() else 0
        if start < size:
            with client.stream("GET", url, headers={"Range": f"bytes={start}-",
                                                     "Accept-Encoding": "identity"}) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if r.headers.get("content-range") != f"bytes {start}-{size-1}/{size}":
                        raise ValueError("invalid range")
                elif start or r.status_code != 200:
                    raise ValueError("range ignored")
                with part.open("ab") as out:
                    for chunk in r.iter_bytes(262144):
                        if out.tell() + len(chunk) > size:
                            raise ValueError("oversized transfer")
                        out.write(chunk)
        if part.stat().st_size < size:
            raise httpx.RemoteProtocolError("short response")
    source = dest if dest.exists() else part
    if source.stat().st_size != size:
        raise ValueError("size mismatch")
    with source.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    expected = meta.get("lfs", {}).get("sha256")
    if expected:
        if digest != expected:
            raise ValueError("SHA-256 mismatch")
    else:
        git = hashlib.sha1(f"blob {size}\0".encode())
        with source.open("rb") as fp:
            for block in iter(lambda: fp.read(1048576), b""):
                git.update(block)
        if git.hexdigest() != meta["blobId"]:
            raise ValueError("Git object mismatch")
    if source == part:
        part.rename(dest)
    return digest


def acquire(entry):
    # Protect a single revision across independent processes and worktrees.
    dest = Path.home()/".cache/huggingface/hub"/("models--"+entry["repo_id"].replace("/", "--"))
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest/(entry["revision"]+".gateb.lock"))):
        return _acquire(entry)


def _acquire(entry):
    repo, rev = entry["repo_id"], entry["revision"]
    root = Path.home()/".cache/huggingface/hub"/("models--"+repo.replace("/", "--"))/"snapshots"/rev
    root.mkdir(exist_ok=True, parents=True)
    report = {"revision": rev}
    failures = 0
    while True:
        before = sum(x.stat().st_size for x in root.glob("*") if x.is_file())
        try:
            with httpx.Client(timeout=90, follow_redirects=True) as client:
                data = client.get(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true").raise_for_status().json()
                if data["sha"] != rev:
                    raise ValueError("revision mismatch")
                files = {x["rfilename"]: x for x in data["siblings"]}
                for name, meta in files.items():
                    if "/" in name or "\\" in name or ":" in name:
                        continue
                    if not name.endswith((".json", ".txt", ".model", ".safetensors", ".jinja")):
                        if name != "pytorch_model.bin" or any(k.endswith(".safetensors") for k in files):
                            continue
                    if name not in report:
                        url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true"
                        report[name] = transfer(client, url, root/name, meta)
                        print(repo, name, report[name], flush=True)
                if not any(k.endswith((".safetensors",".bin")) for k in report):
                    raise ValueError("no weights")
                break
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            error = type(exc).__name__ + str(status or "")
            after = sum(x.stat().st_size for x in root.glob("*") if x.is_file())
            failures = 0 if after > before else failures + 1
            print(repo, error, after, failures, flush=True)
            if failures >= 6 or not (isinstance(exc, httpx.TransportError) or status in (408,429,500,502,503,504)):
                report["error"] = error
                break
            time.sleep(min(300, 10*2**failures))
    target = Path("outputs/B4")/(entry["model_id"]+".json")
    target.parent.mkdir(exist_ok=True, parents=True)
    staging = target.with_suffix(".json.tmp")
    staging.write_text(json.dumps(report, indent=2))
    staging.replace(target)
    return "error" not in report


if __name__ == "__main__":
    selected = [x for x in HF_MODELS if x["model_id"] in IDS]
    if {x["model_id"] for x in selected} != IDS:
        raise SystemExit("Missing registry entries")
    # Small checkpoints first so multi-GB jobs cannot starve the smaller models.
    selected.sort(key=lambda e: next(i for i, prefix in enumerate(
        ("sam2.1", "omdet", "florence", "owlv2", "siglip2", "qwen3")) if e["model_id"].startswith(prefix)))
    with ThreadPoolExecutor(4) as pool:
        if not all(list(pool.map(acquire, selected))):
            raise SystemExit(1)
