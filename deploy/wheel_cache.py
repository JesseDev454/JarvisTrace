"""BuildKit Linux wheel cache for unreliable connections. No model downloads here."""
import concurrent.futures
import hashlib
import json
import http.client as http_client
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen

CACHE = Path("/root/.cache/pip/jt-wheels")


def stream(url, part, open_url=urlopen):
    start = part.stat().st_size if part.exists() else 0
    headers = {"Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"
    with open_url(Request(url, headers=headers), timeout=120) as response:
        if response.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers["Content-Range"] or "")
            if not match or int(match[1]) != start or int(match[2]) + 1 != int(match[3]):
                raise ValueError("Invalid range")
            total = int(match[3])
        elif response.status == 200:
            start = 0
            total = int(response.headers["Content-Length"])
        else:
            raise ValueError("Invalid download status")
        with part.open("ab" if start else "wb") as out:
            while block := response.read(65536):
                if out.tell() + len(block) > total:
                    raise ValueError("Excess bytes")
                out.write(block)
            if out.tell() != total:
                raise OSError("Short read")


def valid(file, digest):
    if not file.is_file():
        return False
    with file.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == digest


def fetch(info):
    # Backend and worker share this mount. Serialize only identical files.
    import fcntl
    url = info["url"]
    digest = info["archive_info"]["hashes"]["sha256"]
    name = unquote(Path(urlparse(url).path).name)
    if (not url.startswith("https://") or "/" in name or not name.endswith(".whl")
            or not re.fullmatch("[0-9a-f]{64}", digest)):
        raise ValueError("Expected hashed HTTPS wheel")
    folder = CACHE/digest
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder/name
    part = folder/"incomplete"
    with (folder/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if valid(dest, digest):
            return dest
        failures = 0
        while True:
            before = part.stat().st_size if part.exists() else 0
            try:
                if before and valid(part, digest):
                    break
                print("Fetching", name, "from", before, flush=True)
                stream(url, part)
                if not valid(part, digest):
                    part.replace(folder/"checksum-failure")
                    raise ValueError("SHA-256 mismatch for "+name)
                break
            except (OSError, EOFError, http_client.HTTPException) as exc:
                if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
                after = part.stat().st_size if part.exists() else 0
                failures = 0 if after > before else failures + 1
                if failures >= 8:
                    raise
                time.sleep(min(120, 3 * 2**failures))
        part.replace(dest)
        print("Verified", name, dest.stat().st_size, flush=True)
        return dest


def resolve(args):
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder)/"plan.json"
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                        "--retries", "8", "--timeout", "120", "--dry-run", "--report", str(report),
                        *args], check=True)
        return [item["download_info"] for item in json.loads(report.read_text())["install"]]


def main(args):
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        local = []
        if "-r" in args:
            torch = [s for s in Path("requirements.txt").read_text().splitlines()
                     if s.startswith(("torch==", "torchvision=="))]
            if len(torch) != 2:
                raise ValueError("Expected pinned PyTorch and torchvision")
            urls = resolve(["--no-deps", "--index-url", "https://download.pytorch.org/whl/cu130", *torch])
            local = list(pool.map(fetch, urls))
        plan = resolve([*map(str, local), *args])
        remote = [item for item in plan if not item["url"].startswith("file:")]
        wheels = list(pool.map(fetch, remote))
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", *map(str, local+wheels)], check=True)
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
