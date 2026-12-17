#!/usr/bin/env bash
# Cloud Shell: (re)create the VM if needed, install Python, start the full v3 rerun as a service (survives reboots).
set -e; ZONE=${ZONE:-us-central1-a}
if ! gcloud compute instances describe tvkan --zone "$ZONE" >/dev/null 2>&1; then
  gcloud compute instances create tvkan --zone "$ZONE" --machine-type t2d-standard-8 \
      --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud --boot-disk-size 30GB; sleep 45
else
  S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
  if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
fi
gcloud compute scp --quiet --zone "$ZONE" rerun_v3.tgz tvkan:~
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command '
  set -e
  sudo systemctl stop tvkan tvkan-rerun 2>/dev/null || true; sudo systemctl disable tvkan 2>/dev/null || true
  if [ ! -f ~/venv/ok ]; then
    sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv >/dev/null
    python3 -m venv ~/venv && ~/venv/bin/pip install -q -U pip
    ~/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
    ~/venv/bin/pip install -q pykan==0.2.8 numpy scipy sympy matplotlib pandas scikit-learn tqdm pyyaml
    ~/venv/bin/python -c "import torch, kan, pandas; print(\"python ok\")" && touch ~/venv/ok
  fi
  mkdir -p ~/tvkan_rerun && tar xzf ~/rerun_v3.tgz -C ~/tvkan_rerun
  echo "tvs_kan.py sha256: $(sha256sum ~/tvkan_rerun/tvkan/code/tvs_kan.py | cut -c1-16)  (frozen v3 = ab7d5d76ddead906)"
  sudo tee /etc/systemd/system/tvkan-rerun.service >/dev/null <<UNIT
[Unit]
Description=TV-KAN v3 full rerun
After=network-online.target
[Service]
User=$USER
ExecStart=/bin/bash $HOME/tvkan_rerun/tvkan/run_all.sh
Restart=on-failure
RestartSec=30
[Install]
WantedBy=multi-user.target
UNIT
  sudo systemctl daemon-reload && sudo systemctl enable --now tvkan-rerun && sleep 5
  tail -n 2 ~/rerun/run_all.log 2>/dev/null; echo started'
echo "Status: bash rerun_status.sh   (about 30 h; the VM stops itself at the end)   Results: bash rerun_fetch.sh"
