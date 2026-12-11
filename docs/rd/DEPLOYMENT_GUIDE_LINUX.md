# JARVIS Trace — On-Premises Ubuntu Linux GPU Server Guide (Deployment C)

> **12 December 2026 · current status** No native Linux runtime acceptance. Do not reuse the Windows PowerShell hook or consider Compose validation complete. [Gate B evidence and reproduction](GATE_B_HANDOVER.md). Earlier material below is historical.

Designed for deployment alongside an organization's existing IP cameras or NVR/DVR infrastructure on a dedicated on-premises Ubuntu 22.04/24.04 LTS server with an NVIDIA GPU (no cloud upload of CCTV footage).

## 1. Network Architecture & Isolation
- **Dual-NIC / VLAN Segmentation (Recommended):**
  - `eth0` (CCTV VLAN, isolated, no internet): Connects MediaMTX to authorized IP cameras / NVR RTSP streams over TCP.
  - `eth1` (Corporate Management LAN): Serves HTTPS browser interface to authorized security/lost-property investigators via Caddy/Nginx reverse proxy.
- **No Cloud Dependency:** All model checkpoints are pre-staged locally; systemd units enforce `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- **Optional Remote Access:** Never expose port 8770 or RTSP directly to the public internet. Require organizational WireGuard/OpenVPN/Tailscale VPN + HTTPS TLS certificates.

## 2. Automated Installation
```bash
sudo mkdir -p /opt/jarvistrace
sudo rsync -a --exclude '.venv*' --exclude 'outputs' ./ /opt/jarvistrace/
sudo bash /opt/jarvistrace/deploy/linux/install_ubuntu_gpu.sh
```

## 3. Systemd Hardening & Service Management
Installed units (`deploy/linux/jarvistrace-api.service`, `jarvistrace-worker.service`):
- Run under unprivileged system account `jarvistrace` with `NoNewPrivileges=true`, `PrivateTmp=true`, `ProtectSystem=strict`, and explicit `ReadWritePaths=/var/lib/jarvistrace /var/log/jarvistrace`.
- Automatic restart on crash (`Restart=always`, `RestartSec=5`).
- Check status & logs:
  ```bash
  sudo systemctl status jarvistrace-api jarvistrace-worker
  sudo journalctl -u jarvistrace-worker -f
  ```

## 4. Commissioning Existing CCTV Cameras
1. Run `python3 tools/camera_compatibility_probe.py --discover-onvif` on the CCTV VLAN to list ONVIF transmitters (or configure manual RTSP URLs for non-ONVIF NVRs).
2. Run `python3 tools/camera_compatibility_probe.py --probe "rtsp://user:pass@192.168.10.21:554/Streaming/Channels/101"` — verifies codec, resolution, FPS, and H.264 browser compatibility while automatically redacting credentials from stdout/logs.
3. Add each authorized camera alias in `/etc/mediamtx/mediamtx.yml` with `rtspTransport: tcp` and `sourceOnDemand: no`, keeping credentials strictly in root-owned 0600 environment files outside the application database and Git.
4. Register the alias in JARVIS Trace Admin -> Cameras, verify live status (`online`), and confirm recording segment closure and indexing transition to `Ready`.
