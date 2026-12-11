# JARVIS Trace — Camera Compatibility & Assessment Guide

JARVIS Trace is designed to integrate alongside compatible existing IP cameras and NVR/DVR infrastructure without forcing camera hardware replacement. However, **not every CCTV brand, firmware, or recorder configuration is compatible out of the box.**

## 1. Compatibility Tiers

| Tier | Stream Specification | JARVIS Trace Support |
| --- | --- | --- |
| **Native Compatible (Recommended)** | RTSP over TCP, **H.264 (AVC)**, 1920×1080, 15–30 FPS CFR, GOP 1–2 seconds, `yuv420p` | Zero-transcode pass-through via MediaMTX; direct browser HLS/MP4 playback; full optical & fine-grained indexing |
| **Compatible with Substream / Transcode** | RTSP over TCP, **H.265 (HEVC)** main stream or MJPEG | Use camera's H.264 secondary stream if ≥ 720p, or configure upstream FFmpeg/NVENC H.264 transcode before MediaMTX |
| **Incompatible / Requires Replacement** | Proprietary encrypted cloud-only protocols (no local RTSP/ONVIF), analog coaxial DVR without RTSP output, < 480p resolution, or severe VFR (< 5 FPS) | Not supported for automated ingestion |

## 2. Pre-Deployment Camera Assessment Procedure
Run the included probe tool (`tools/camera_compatibility_probe.py`) for every candidate camera prior to pilot commitment:
```powershell
# 1. Optional LAN ONVIF discovery (UDP multicast 239.255.255.250:3702)
python tools/camera_compatibility_probe.py --discover-onvif

# 2. Assess a specific authorized RTSP stream (credentials are automatically redacted from all output)
python tools/camera_compatibility_probe.py --probe "rtsp://<user>:<pass>@<camera-ip>:554/<stream-path>"
```

### Mandatory Pre-Commissioning Checklist
1. **Authentication:** Dedicated read-only RTSP viewer account created on camera/NVR (never reuse admin credentials).
2. **Transport:** RTSP over **TCP** verified (UDP drops packets on congested campus LANs, corrupting H.264 keyframes).
3. **Keyframes (GOP):** Confirm I-frame interval ≤ 2 seconds for crisp seek accuracy and clean 60-second segment splits.
4. **Reconnect Recovery:** Physically unplug or interrupt camera stream for 30 seconds; confirm MediaMTX reconnects automatically and JARVIS Trace resumes segment registration without manual restart.
5. **Optical Suitability:** Verify target desk/corridor objects span at least **64 × 64 px** if OCR/stickers are required (see `CAMERA_CAPABILITY_GUIDE.md`).
