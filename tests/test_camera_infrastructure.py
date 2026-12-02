from src.camera_infrastructure import camera_health, open_live_asset


def test_camera_health_distinguishes_offline_unknown_and_disabled():
    rows = [
        dict(camera_id="A", mtx_path="a", source_type="rtsp", enabled=True),
        dict(camera_id="B", mtx_path="b", source_type="mediamtx", enabled=True),
        dict(camera_id="C", mtx_path="c", source_type="mediamtx", enabled=False),
    ]
    paths = {"a": {"ready": True, "readyTime": "2026-12-01T09:00:00Z"}}
    assert [camera_health(row, paths)["connection_status"] for row in rows] == [
        "online", "offline", "disabled",
    ]
    assert camera_health(rows[0], None)["connection_status"] == "unknown"
    assert camera_health(rows[0], paths)["connected_since"] == "2026-12-01T09:00:00Z"


def test_live_master_skips_mediamtx_cookie_probe(monkeypatch):
    from unittest.mock import Mock

    opener = Mock()
    monkeypatch.setattr("src.camera_infrastructure.build_opener", lambda *_: opener)
    open_live_asset("CAM-A", "index.m3u8")
    opener.open.assert_called_once_with(
        "http://127.0.0.1:8888/CAM-A/index.m3u8?cookieCheck=1", timeout=10)
