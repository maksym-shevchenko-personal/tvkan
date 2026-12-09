#!/usr/bin/env bash
# Runs on the VM once: Python environment + a systemd service that survives reboots.
set -e
cd "$(dirname "$(readlink -f "$0")")/.."
D=$PWD
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv >/dev/null
if [ ! -f .venv/ok ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -U pip
  .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install -q -r requirements.txt
  .venv/bin/python -c "import torch, kan; print('torch', torch.__version__, 'ok')"
  touch .venv/ok
fi
echo "tvs_kan.py sha256: $(sha256sum tvs_kan.py | cut -c1-16)  (frozen v3 = ab7d5d76ddead906)"
sudo tee /etc/systemd/system/tvkan.service >/dev/null <<UNIT
[Unit]
Description=TV-KAN Feynman benchmark
After=network-online.target
[Service]
User=$USER
WorkingDirectory=$D
Environment=WORKERS=${WORKERS:-$(nproc)}
ExecStart=/bin/bash $D/gcp/run_all.sh
Restart=on-failure
RestartSec=30
[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now tvkan
sleep 5; tail -n 3 results/progress.log
