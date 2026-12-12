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
