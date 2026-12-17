#!/usr/bin/env bash
# Cloud Shell: start the existing VM (or recreate it), upload more_v3.tgz, run seeds 5-9 of the 2x2 variants as a service.
set -e; ZONE=${ZONE:-us-central1-a}
if ! gcloud compute instances describe tvkan --zone "$ZONE" >/dev/null 2>&1; then
  echo "VM tvkan not found: the earlier results (~/rerun) are gone with it. Run rerun.sh instead."; exit 1
fi
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
gcloud compute scp --quiet --zone "$ZONE" more_v3.tgz tvkan:~
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command '
  set -e
  test -f ~/venv/ok || { echo "python venv missing on the VM"; exit 1; }
  test -d ~/rerun/feynman || { echo "~/rerun/feynman missing on the VM"; exit 1; }
  rm -f ~/rerun/DONE_MORE
  mkdir -p ~/tvkan_more && tar xzf ~/more_v3.tgz -C ~/tvkan_more
  echo "tvs_kan.py sha256: $(sha256sum ~/tvkan_more/tvkan/code/tvs_kan.py | cut -c1-16)  (frozen v3 = ab7d5d76ddead906)"
  sudo tee /etc/systemd/system/tvkan-more.service >/dev/null <<UNIT
[Unit]
Description=TV-KAN v3 2x2 seeds 5-9
After=network-online.target
[Service]
User=$USER
ExecStart=/bin/bash $HOME/tvkan_more/tvkan/run_more.sh
Restart=on-failure
RestartSec=30
[Install]
WantedBy=multi-user.target
UNIT
  sudo systemctl daemon-reload && sudo systemctl enable --now tvkan-more && sleep 5
  tail -n 1 ~/rerun/run_all.log; echo started'
echo "Status: bash more_status.sh   (about 7 h; the VM stops itself at the end)   Results: bash rerun_fetch.sh"
