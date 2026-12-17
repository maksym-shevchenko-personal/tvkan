#!/usr/bin/env bash
# Cloud Shell: (re)create the VM if needed, install Python, start the pulsar (Appendix C) runs.   bash star.sh
set -e; ZONE=${ZONE:-us-central1-a}
if ! gcloud compute instances describe tvkan --zone "$ZONE" >/dev/null 2>&1; then
  gcloud compute instances create tvkan --zone "$ZONE" --machine-type t2d-standard-8 \
      --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud --boot-disk-size 30GB
  sleep 45
else
  S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
  if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
fi
gcloud compute scp --quiet --zone "$ZONE" star_v3.tgz tvkan:~
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command '
  set -e
  if [ ! -f ~/venv/ok ]; then
    sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv >/dev/null
    python3 -m venv ~/venv && ~/venv/bin/pip install -q -U pip
    ~/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
    ~/venv/bin/pip install -q pykan==0.2.8 numpy scipy sympy matplotlib pandas scikit-learn tqdm pyyaml
    ~/venv/bin/python -c "import torch, kan, pandas; print(\"python ok\")" && touch ~/venv/ok
  fi
  rm -rf ~/star_v3 && mkdir ~/star_v3 && tar xzf ~/star_v3.tgz -C ~/star_v3 && cd ~/star_v3
  echo "tvs_kan.py sha256: $(sha256sum tvs_kan.py | cut -c1-16)  (frozen v3 = ab7d5d76ddead906)"
  PY=~/venv/bin/python setsid nohup bash run.sh > run.out 2>&1 < /dev/null & sleep 3
  echo "pulsar runs started on $(nproc) cores"'
echo "Status: bash star_status.sh   (~20-30 min; the VM stops itself at the end)   Results: bash star_fetch.sh"
