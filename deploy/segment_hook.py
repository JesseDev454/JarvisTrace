"""Linux recorder completion only. Pending notifications survive API outages."""
import datetime
import http.client
import json
import os
from pathlib import Path
import time
import uuid


def notify(root, token, stream, path, port=8770):
    if not token.strip() or not stream or not path:
        raise ValueError("Missing hook configuration")
    spool = root / ".notifications"
    spool.mkdir(mode=0o700, exist_ok=True)
    tmp = spool / (uuid.uuid4().hex + ".tmp")
    pending = tmp.with_suffix(".pending.json")
    data = json.dumps(dict(path=stream, segment_path=path,
                           notified_at=datetime.datetime.now(datetime.timezone.utc).isoformat())).encode()
    with tmp.open("xb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    tmp.rename(pending)
    for attempt in range(4):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        try:
            conn.request("POST", "/api/mediamtx/segment", data,
                         {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
            status = conn.getresponse().status
            if status == 202:
                pending.unlink(missing_ok=True)
                return
            if 400 <= status < 500 and status not in (408, 429):
                break
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        if attempt < 3:
            time.sleep(2**attempt)
    raise RuntimeError("Segment notification pending reconciliation")


if __name__ == "__main__":
    notify(Path("/recordings"), os.environ["JARVISTRACE_MEDIAMTX_TOKEN"],
           os.environ["MTX_PATH"], os.environ["MTX_SEGMENT_PATH"])
