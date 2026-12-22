#!/usr/bin/env bash
# Cloud Shell, in the folder with tvkan_abl.tgz:   bash abl_start.sh
# Creates a SEPARATE VM tvkan-abl (t2d-standard-8, the rerun's machine type), installs the rerun's package versions,
# starts the 380 voting-off runs as a service. Does not touch the VM tvkan.
set -e; ZONE=${ZONE:-us-central1-a}; VM=tvkan-abl
if ! gcloud compute instances describe $VM --zone "$ZONE" >/dev/null 2>&1; then
  gcloud compute instances create $VM --zone "$ZONE" --machine-type t2d-standard-8 \
      --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud --boot-disk-size 30GB; sleep 45
else
  S=$(gcloud compute instances describe $VM --zone "$ZONE" --format="value(status)")
  if [ "$S" != RUNNING ]; then gcloud compute instances start $VM --zone "$ZONE"; sleep 45; fi
fi
gcloud compute scp --quiet --zone "$ZONE" tvkan_abl.tgz $VM:~
gcloud compute ssh --quiet $VM --zone "$ZONE" --command '
  set -e
  if [ ! -f ~/venv/ok ]; then
    sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv >/dev/null
    python3 -m venv ~/venv && ~/venv/bin/pip install -q -U pip
    ~/venv/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    ~/venv/bin/pip install -q pykan==0.2.8 numpy==2.5.5 scipy==1.18.1 sympy==1.14.0 matplotlib==3.11.2 pandas==3.1.2 scikit-learn==1.9.1 tqdm==4.70.1 PyYAML==6.0.4
    ~/venv/bin/python -c "import torch, kan; print(\"python ok\", torch.__version__)" && touch ~/venv/ok
  fi
  mkdir -p ~/abl && tar xzf ~/tvkan_abl.tgz -C ~/abl
  echo "tvs_kan.py sha256: $(sha256sum ~/abl/tvkan/code/tvs_kan.py | cut -c1-16)  (frozen v3 = ab7d5d76ddead906)"
  sudo tee /etc/systemd/system/tvkan-abl.service >/dev/null <<UNIT
[Unit]
Description=TV-KAN voting-off ablation
After=network-online.target
[Service]
User=$USER
ExecStart=/bin/bash $HOME/abl/tvkan/run_abl.sh
Restart=on-failure
RestartSec=30
[Install]
WantedBy=multi-user.target
UNIT
  sudo systemctl daemon-reload && sudo systemctl enable --now tvkan-abl && sleep 5
  tail -n 2 ~/abl/tvkan/results/progress.log 2>/dev/null; echo started'
echo "Status: bash abl_status.sh   (about 4 h; the VM stops itself at the end)   Results: bash abl_fetch.sh"
