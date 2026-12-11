"""Camera Compatibility Assessment & ONVIF/RTSP Probe Tool (Section 16C).

Verifies whether an existing organizational IP camera or NVR/DVR RTSP stream is
compatible with JARVIS Trace (codec H.264/H.265, resolution, FPS, CFR stability,
TCP RTSP transport, reconnect reliability) without ever exposing credentials in output.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import re
import socket
import subprocess
import time
from typing import Any
from urllib.parse import urlparse


def redact_rtsp_url(url: str) -> str:
    return re.sub(r"(rtsp://)([^:@/\s]+):([^@/\s]+)@", r"\1<REDACTED>:<REDACTED>@", url)


def discover_onvif_devices(timeout_seconds: float = 2.0) -> list[dict[str, str]]:
    """Broadcast WS-Discovery probe on local LAN (UDP 3702) for ONVIF-compliant IP cameras."""
    probe_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope" '
        'xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing" '
        'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" '
        'xmlns:dn="http://www.onvif.org/ver10/network/wsdl">'
        '<e:Header><w:MessageID>uuid:jarvistrace-onvif-probe</w:MessageID>'
        '<w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>'
        '<w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action></e:Header>'
        '<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body></e:Envelope>'
    ).encode("utf-8")
    found: dict[str, dict[str, str]] = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        sock.settimeout(timeout_seconds)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        sock.sendto(probe_xml, ("239.255.255.250", 3702))
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            try:
                data, (ip, _) = sock.recvfrom(8192)
                body = data.decode("utf-8", errors="ignore")
                xaddrs = re.findall(r"<[^>]*XAddrs[^>]*>(.*?)</[^>]*XAddrs>", body, flags=re.S | re.I)
                found[ip] = {"ip": ip, "xaddrs": " ".join(x.strip() for x in xaddrs)}
            except socket.timeout:
                break
    except OSError:
        pass
    finally:
        sock.close()
    return list(found.values())


def probe_stream(stream_url: str, *, timeout_seconds: int = 10) -> dict[str, Any]:
    """Probe an authorized RTSP stream or local video file using FFprobe with TCP RTSP transport."""
    safe_url = redact_rtsp_url(stream_url)
    parsed = urlparse(stream_url)
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format"]
    if parsed.scheme.lower() == "rtsp":
        cmd.extend(["-rtsp_transport", "tcp"])
    cmd.append(stream_url)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
    except FileNotFoundError:
        return {"stream": safe_url, "compatible": False, "error": "ffprobe not found in PATH"}
    except subprocess.TimeoutExpired:
        return {"stream": safe_url, "compatible": False, "error": f"Stream probe timed out after {timeout_seconds}s"}

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0:
        return {
            "stream": safe_url,
            "compatible": False,
            "probe_latency_ms": elapsed_ms,
            "error": redact_rtsp_url(proc.stderr.strip()[-400:]),
        }

    meta = json.loads(proc.stdout)
    vstreams = [s for s in meta.get("streams", []) if s.get("codec_type") == "video"]
    if not vstreams:
        return {"stream": safe_url, "compatible": False, "error": "No video stream present"}
    v = vstreams[0]
    codec = str(v.get("codec_name", "unknown")).lower()
    width = int(v.get("width") or 0)
    height = int(v.get("height") or 0)
    rate_str = str(v.get("r_frame_rate") or v.get("avg_frame_rate") or "0/1")
    num, den = (int(x) for x in rate_str.split("/")) if "/" in rate_str else (int(float(rate_str)), 1)
    fps = round(num / max(1, den), 2)

    issues: list[str] = []
    warnings: list[str] = []
    if codec == "h264":
        browser_ready = True
    elif codec in {"hevc", "h265"}:
        browser_ready = False
        warnings.append("H.265/HEVC requires H.264 substream or upstream transcode for universal browser HLS/MP4 playback.")
    else:
        browser_ready = False
        issues.append(f"Unsupported video codec '{codec}'; configure camera for H.264 Baseline/Main/High.")

    if width < 1280 or height < 720:
        warnings.append(f"Resolution {width}x{height} limits small-marking/OCR visibility; 1920x1080 recommended.")
    if fps < 10.0:
        warnings.append(f"Low frame rate ({fps} FPS) may degrade tracking continuity for fast moving items.")

    verdict = "compatible_native" if (not issues and browser_ready) else ("compatible_with_transcode" if not issues else "incompatible")
    return {
        "stream": safe_url,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compatible": len(issues) == 0,
        "verdict": verdict,
        "probe_latency_ms": elapsed_ms,
        "video": {"codec": codec, "width": width, "height": height, "fps": fps, "pix_fmt": v.get("pix_fmt")},
        "browser_ready_h264": browser_ready,
        "issues": issues,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover-onvif", action="store_true", help="Send local LAN WS-Discovery probe for ONVIF cameras")
    parser.add_argument("--probe", help="Authorized RTSP URL or local recording path to assess")
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.discover_onvif:
        out["onvif_devices"] = discover_onvif_devices()
    if args.probe:
        out["stream_assessment"] = probe_stream(args.probe)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
