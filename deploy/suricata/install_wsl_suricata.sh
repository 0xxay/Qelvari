#!/usr/bin/env bash
# install_wsl_suricata.sh — Turnkey WSL2 / Ubuntu 24.04 NIDS + Qelvari Deployment Script
set -euo pipefail

REPO_DIR="${1:-/mnt/d/ppflids}"
VENV_DIR="/opt/qelvari-venv"

echo "[1/4] Installing Suricata NIDS & Python venv packages..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq suricata python3-venv python3-pip jq curl procps

echo "[2/4] Configuring Suricata EVE JSON flow stream & Qelvari dynamic rule hot-reload..."
mkdir -p /var/log/suricata /var/lib/suricata/rules /var/run/suricata
touch /var/lib/suricata/rules/qelvari_dynamic.rules /var/log/suricata/eve.json
chmod -R 777 /var/log/suricata /var/lib/suricata/rules

cp "${REPO_DIR}/deploy/suricata/suricata-qelvari.yaml" /etc/suricata/qelvari-overlay.yaml
if ! grep -q "qelvari-overlay.yaml" /etc/suricata/suricata.yaml; then
  printf "\n# Qelvari PPFL-IDS Real-Time NIDS/SIEM Overlay\ninclude: /etc/suricata/qelvari-overlay.yaml\n" >> /etc/suricata/suricata.yaml
fi

echo "[3/4] Validating Suricata engine configuration (suricata -T)..."
suricata -T -c /etc/suricata/suricata.yaml

echo "[4/4] Provisioning isolated Linux Python runtime at ${VENV_DIR}..."
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  python3 -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/pip" install --upgrade pip -q
"${VENV_DIR}/bin/pip" install --index-url https://download.pytorch.org/whl/cpu torch -q
"${VENV_DIR}/bin/pip" install -r "${REPO_DIR}/requirements.txt" uvicorn httpx -q

echo "[READY] Suricata + Qelvari NIDS/SOC/SIEM environment provisioned."
