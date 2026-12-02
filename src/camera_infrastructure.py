"""Read readiness from the workstation's MediaMTX instance."""
import json
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def open_live_asset(path, asset, session=None):
    opener = build_opener(ProxyHandler({}), NoRedirect())
    # MediaMTX probes cookies before serving a new playlist. The same-origin
    # proxy can skip that probe without following or forwarding a redirect.
    query = ""
    if session:
        query = f"?session={session}"
    elif asset == "index.m3u8":
        query = "?cookieCheck=1"
    return opener.open(f"http://127.0.0.1:8888/{path}/{asset}{query}", timeout=10)


def media_paths():
    opener = build_opener(ProxyHandler({}))
    paths = {}
    try:
        page = 0
        while True:
            with opener.open(
                f"http://127.0.0.1:9997/v3/paths/list?itemsPerPage=100&page={page}",
                timeout=0.5,
            ) as response:
                payload = json.load(response)
            paths.update((item["name"], item) for item in (payload["items"] or []))
            page += 1
            if page >= payload["pageCount"]:
                return paths
    except (OSError, ValueError, TypeError, KeyError):
        return None


def camera_health(camera, paths):
    connected_since = None
    if not camera.get("enabled", True):
        status = "disabled"
    elif camera["source_type"] == "upload":
        status = "upload only"
    elif paths is None:
        status = "unknown"
    else:
        path = paths.get(camera.get("mtx_path"), {})
        status = "online" if path.get("ready") is True else "offline"
        if status == "online":
            connected_since = path.get("readyTime")
    live_url = None
    if status == "online":
        live_url = f"/api/cameras/{camera['camera_id']}/live/index.m3u8"
    return {**camera, "connection_status": status, "connected_since": connected_since, "live_url": live_url}
