#!/usr/bin/env bash
# Cloud Shell:  bash ext.sh      queues A (modules, shared feature), B (ring, link, weak signal), C (Occam), then D
#                                (Feynman grid extension), one after another; the VM stops itself at the end.
#                                Results can be fetched at any time with ext_fetch.sh.
#   Q=E bash ext.sh             only the voting-knob screening (150 runs, ~2 h), after queue D has finished
set -e; ZONE=${ZONE:-us-central1-a}; Q=${Q:-A,B,C,D}
if ! gcloud compute instances describe tvkan --zone "$ZONE" >/dev/null 2>&1; then
  echo "VM tvkan not found: the saved Feynman models (~/rerun) are gone with it."; exit 1
fi
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" = RUNNING ] && [ -z "$FORCE" ] && gcloud compute ssh --quiet tvkan --zone "$ZONE" --command "systemctl is-active --quiet tvkan-ext" 2>/dev/null; then
  echo "Queues are still running on the VM (see bash ext_status.sh); run this again once they finish and the VM stops."; exit 1
fi
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
gcloud compute scp --quiet --zone "$ZONE" ext_v3.tgz tvkan:~
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command "
  set -e
  test -f ~/venv/ok || { echo 'python venv missing on the VM'; exit 1; }
  test -d ~/rerun/feynman/models || { echo '~/rerun/feynman/models missing on the VM'; exit 1; }
  echo \"saved Feynman models: \$(ls ~/rerun/feynman/models | grep -c '\.pt\$') (expected 2840)\"
  sudo systemctl stop tvkan-ext 2>/dev/null || true
  rm -rf ~/tvkan_ext && mkdir -p ~/tvkan_ext && tar xzf ~/ext_v3.tgz -C ~/tvkan_ext
  echo \"tvs_kan.py sha256: \$(sha256sum ~/tvkan_ext/tvkan/code/tvs_kan.py | cut -c1-16)  (frozen v3 = ab7d5d76ddead906)\"
  echo $Q > ~/ext_queues
  sudo tee /etc/systemd/system/tvkan-ext.service >/dev/null <<UNIT
[Unit]
Description=TV-KAN X_* tasks and Feynman grid extension
After=network-online.target
[Service]
User=\$USER
ExecStart=/bin/bash \$HOME/tvkan_ext/tvkan/run_ext.sh
Restart=on-failure
RestartSec=30
[Install]
WantedBy=multi-user.target
UNIT
  sudo systemctl daemon-reload && sudo systemctl enable --now tvkan-ext && sleep 5
  tail -n 2 ~/ext/progress.log 2>/dev/null; echo started queues $Q"
echo "Status: bash ext_status.sh   Results so far: bash ext_summary.sh [X_modules]   Download: bash ext_fetch.sh [X_shared]"
