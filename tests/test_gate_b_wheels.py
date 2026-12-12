import hashlib
from io import BytesIO

import pytest

from deploy.wheel_cache import stream, valid


def response(status, data, span=None):
    result = BytesIO(data)
    result.status = status
    result.headers = {"Content-Length": str(len(data)), "Content-Range": span}
    return result


@pytest.mark.parametrize("honors_range", [True, False])
def test_resume_or_restart(tmp_path, honors_range):
    part = tmp_path/"incomplete"
    part.write_bytes(b"abc")

    def request(req, timeout):
        assert req.get_header("Range") == "bytes=3-"
        return response(206, b"def", "bytes 3-5/6") if honors_range else response(200,b"abcdef")

    stream("https://example.test", part, request)
    assert valid(part, hashlib.sha256(b"abcdef").hexdigest())
    assert not valid(part, hashlib.sha256(b"abcdefg").hexdigest())


def test_wrong_start_does_not_change_existing_bytes(tmp_path):
    part = tmp_path/"incomplete"
    part.write_bytes(b"abc")
    with pytest.raises(ValueError, match="Invalid range"):
        stream("https://example.test", part, lambda *a, **k: response(206,b"def","bytes 2-4/5"))
    assert part.read_bytes() == b"abc"


def test_recoverable_interruption(tmp_path):
    part = tmp_path/"incomplete"
    result = response(200, b"abc")
    result.headers["Content-Length"] = "6"
    with pytest.raises(OSError, match="Short read"):
        stream("https://example.test", part, lambda *a, **k: result)
    assert part.read_bytes() == b"abc"
