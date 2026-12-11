#!/usr/bin/env bash
# start_live_sensor.sh — Starts live Suricata NIDS (eth0) + Qelvari SOC Console (:8000) in WSL2/Linux
set -euo pipefail

IFACE="${1:-eth0}"
REPO_DIR="${2:-/mnt/d/ppflids}"
VENV_DIR="/opt/qelvari-venv"

cp "${REPO_DIR}/deploy/suricata/suricata-qelvari.yaml" /etc/suricata/qelvari-overlay.yaml

# Stop any prior instances without matching current shell cmdline
systemctl stop suricata 2>/dev/null || true
pkill -9 -x Suricata-Main 2>/dev/null || true
pkill -9 -f "[u]vicorn app.main:app" 2>/dev/null || true
rm -f /var/run/suricata.pid /run/suricata.pid

mkdir -p /var/log/suricata /var/lib/suricata/rules
: > /var/log/suricata/eve.json
: > /var/lib/suricata/rules/qelvari_dynamic.rules
chmod -R 777 /var/log/suricata /var/lib/suricata/rules

echo "[1/3] Validating Suricata 7 configuration..."
suricata -T -c /etc/suricata/suricata.yaml

echo "[2/3] Starting Suricata NIDS live capture on interface ${IFACE}..."
suricata -c /etc/suricata/suricata.yaml -i "${IFACE}" -D --pidfile /var/run/suricata.pid

echo "[3/3] Starting Qelvari FastAPI SOC & SIEM Server on 0.0.0.0:8000..."
nohup env \
  PYTHONPATH="${REPO_DIR}" \
  QELVARI_EVE_PATH="/var/log/suricata/eve.json" \
  QELVARI_DYNAMIC_RULES_PATH="/var/lib/suricata/rules/qelvari_dynamic.rules" \
  "${VENV_DIR}/bin/uvicorn" app.main:app --host 0.0.0.0 --port 8000 \
  >/var/log/suricata/qelvari_uvicorn.log 2>&1 < /dev/null &

for _ in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

sleep 1
echo "[LIVE] Active sensor status:"
pgrep -af Suricata || pidof suricata || true
curl -fsS http://127.0.0.1:8000/api/suricata/status | jq '{silo_identity, eve_path, eve_exists, suricata_daemon, active_dynamic_rules_count}'
