import hashlib

import httpx
import pytest

from tools.gate_b_acquire import transfer


def test_resume(tmp_path):
    path = tmp_path/"weights"
    part = tmp_path/"weights.gateb.part"
    part.write_bytes(b"abc")
    meta = dict(size=6, lfs=dict(sha256=hashlib.sha256(b"abcdef").hexdigest()))

    def serve(request):
        assert request.headers["range"] == "bytes=3-"
        return httpx.Response(206, headers={"Content-Range":"bytes 3-5/6"}, content=b"def")

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        for _ in range(2):
            assert transfer(client, "https://example.test", path, meta) == meta["lfs"]["sha256"]
    assert path.read_bytes() == b"abcdef" and not part.exists()


@pytest.mark.parametrize("code,block", [(200,b"abcdef"), (206,b"xyz")])
def test_no_bad_publish(tmp_path, code, block):
    path = tmp_path/"weights"
    part = tmp_path/"weights.gateb.part"
    part.write_bytes(b"abc")
    meta = dict(size=6, lfs=dict(sha256=hashlib.sha256(b"abcdef").hexdigest()))
    response = httpx.Response(code, headers={"Content-Range":"bytes 3-5/6"}, content=block)
    with httpx.Client(transport=httpx.MockTransport(lambda req: response)) as client:
        with pytest.raises(ValueError):
            transfer(client, "https://example.test", path, meta)
    assert not path.exists() and part.read_bytes().startswith(b"abc")


def test_metadata(tmp_path):
    path = tmp_path/"config.json"
    meta = dict(size=2, blobId=hashlib.sha1(b"blob 2\0{}").hexdigest())
    response = httpx.Response(200, content=b"{}")
    with httpx.Client(transport=httpx.MockTransport(lambda req: response)) as client:
        transfer(client, "https://example.test", path, meta)
    assert path.read_bytes() == b"{}"


def test_two_downloaders_serialize_one_revision(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    from tools import gate_b_acquire as module

    monkeypatch.setattr(module.Path, "home", lambda: tmp_path)
    barrier = threading.Barrier(2)
    shared = threading.Lock()

    def probe(entry):
        assert shared.acquire(blocking=False)
        try:
            time.sleep(.1)
        finally:
            shared.release()
        return True

    def start(_):
        barrier.wait(timeout=5)
        return module.acquire(dict(repo_id="test/fixture", revision="abc"))

    monkeypatch.setattr(module, "_acquire", probe)
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(start, range(2))) == [True, True]


def test_cache_status_requires_completed_receipt(tmp_path):
    import json
    from tools.gate_b_cache_status import inspect_entry

    entry = dict(repo_id="test/model", revision="abc", model_id="sample")
    root = tmp_path/"models--test--model"/"snapshots"/"abc"
    root.mkdir(parents=True)
    part = root/"model.safetensors.gateb.part"
    part.write_bytes(b"abc")
    assert inspect_entry(entry, tmp_path, tmp_path)["state"] == "partial"
    dest = root/"model.safetensors"
    part.rename(dest)
    assert not inspect_entry(entry, tmp_path, tmp_path)["verified"]
    (root/"config.json").write_bytes(b"{}")
    receipt = {"revision":"abc", "model.safetensors":hashlib.sha256(b"abc").hexdigest(),
               "config.json":hashlib.sha256(b"{}").hexdigest()}
    (tmp_path/"sample.json").write_text(json.dumps(receipt))
    assert inspect_entry(entry, tmp_path, tmp_path)["verified"]
    dest.write_bytes(b"xxx")
    assert inspect_entry(entry, tmp_path, tmp_path)["state"] == "digest mismatch"
