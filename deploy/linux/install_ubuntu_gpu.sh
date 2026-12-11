#!/usr/bin/env bash
# JARVIS Trace — On-Premises Ubuntu Linux GPU Server Installer (Deployment C)
# Verified structure for Ubuntu 22.04 / 24.04 LTS with NVIDIA GPU + CUDA drivers.
set -euo pipefail

INSTALL_DIR="${JARVISTRACE_HOME:-/opt/jarvistrace}"
SERVICE_USER="${JARVISTRACE_USER:-jarvistrace}"

echo "[1/6] Checking prerequisites (NVIDIA GPU, FFmpeg, Python 3.12, PostgreSQL)..."
command -v nvidia-smi >/dev/null || { echo "ERROR: nvidia-smi not found. Install NVIDIA driver first."; exit 1; }
command -v ffmpeg >/dev/null || sudo apt-get update && sudo apt-get install -y ffmpeg python3.12 python3.12-venv postgresql-client curl

echo "[2/6] Creating dedicated system account and directories..."
id -u "$SERVICE_USER" >/dev/null 2>&1 || sudo useradd --system --create-home --shell /usr/sbin/nologin "$SERVICE_USER"
sudo mkdir -p "$INSTALL_DIR" /var/lib/jarvistrace/managed /var/lib/jarvistrace/recordings /var/lib/jarvistrace/fine_grained /var/log/jarvistrace
sudo chown -R "$SERVICE_USER:$SERVICE_USER" "$INSTALL_DIR" /var/lib/jarvistrace /var/log/jarvistrace

echo "[3/6] Creating isolated Python virtual environment..."
sudo -u "$SERVICE_USER" python3.12 -m venv "$INSTALL_DIR/.venv"
sudo -u "$SERVICE_USER" "$INSTALL_DIR/.venv/bin/pip" install --upgrade pip
sudo -u "$SERVICE_USER" "$INSTALL_DIR/.venv/bin/pip" install \
  torch torchvision ultralytics open_clip_torch transformers accelerate \
  sahi rapidfuzz qwen-vl-utils rapidocr-onnxruntime kornia \
  fastapi uvicorn psycopg[binary] pgvector sqlalchemy alembic redis rq psutil nvidia-ml-py

echo "[4/6] Applying database migrations..."
sudo -u "$SERVICE_USER" "$INSTALL_DIR/.venv/bin/python" -m src.stage10 migrate

echo "[5/6] Installing hardened systemd units..."
sudo cp "$INSTALL_DIR/deploy/linux/jarvistrace-api.service" /etc/systemd/system/
sudo cp "$INSTALL_DIR/deploy/linux/jarvistrace-worker.service" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable jarvistrace-api.service jarvistrace-worker.service

echo "[6/6] Starting services and verifying health..."
sudo systemctl restart jarvistrace-api.service jarvistrace-worker.service
sleep 3
curl -fsS http://127.0.0.1:8770/api/system/health
echo ""
echo "JARVIS Trace on-premises Linux GPU deployment complete."
