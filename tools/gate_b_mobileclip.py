"""Resume official v8.4.0 MobileCLIP assets without accepting unverified bytes."""
import concurrent.futures
import hashlib
from pathlib import Path
import time
import httpx
from tools.gate_b_prompted import DEPENDENCIES, MODELS


def resume(name, size, deadline):
    filename, digest = DEPENDENCIES[name]
    target = MODELS / filename
    partial = target.with_suffix(".gateb.part")
    url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"+filename
    if not target.exists():
        with httpx.Client(timeout=35,follow_redirects=True) as client:
            for attempt in range(5):
                if time.monotonic()>=deadline:
                    break
                start = partial.stat().st_size if partial.exists() else 0
                if start>=size:
                    break
                try:
                    with client.stream("GET",url,headers={"Range":f"bytes={start}-","Accept-Encoding":"identity"}) as resp:
                        resp.raise_for_status()
                        if resp.status_code!=206 or resp.headers.get("content-range")!=f"bytes {start}-{size-1}/{size}":
                            raise ValueError("Unexpected range response")
                        with partial.open("ab") as out:
                            for block in resp.iter_bytes(131072):
                                out.write(block)
                                if time.monotonic()>deadline:
                                    break
                except httpx.TransportError as exc:
                    print(filename,type(exc).__name__,flush=True)
                    time.sleep(2**attempt)
    path = target if target.exists() else partial
    if not path.exists() or path.stat().st_size!=size:
        print(filename,"partial",path.stat().st_size if path.exists() else 0,flush=True)
        return False
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("SHA-256 mismatch for "+filename)
    if path!=target:
        path.rename(target)
    print(filename,"verified",digest,flush=True)
    return True


if __name__=="__main__":
    deadline = time.monotonic()+900
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(resume,mid,size,deadline) for mid,size in
                [("yoloe-26s-seg",253794476),("yoloe-11s-seg",599764649)]]
        if not all([j.result() for j in jobs]):
            raise SystemExit("Acquisition incomplete")
