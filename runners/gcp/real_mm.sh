#!/usr/bin/env bash
# Cloud Shell: bash real_mm.sh   the three real data sets with inputs scaled to [-1, 1] (frozen v3, ~1-1.5 h on 8 cores).
# Safe to start while queue E runs: the VM job waits for it, then runs, then stops the VM.
set -e; ZONE=${ZONE:-us-central1-a}
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
gcloud compute scp --quiet --zone "$ZONE" real_mm.tgz tvkan:~
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command '
  set -e; mkdir -p ~/real_mm && tar xzf ~/real_mm.tgz -C ~
  echo "tvs_kan.py sha256: $(sha256sum ~/real_mm/tvs_kan.py | cut -c1-16)  (frozen v3 = ab7d5d76ddead906)"
  pkill -f "^bash run_mm.sh" 2>/dev/null || true; cd ~/real_mm && (setsid nohup bash run_mm.sh > run_mm.out 2>&1 < /dev/null &)
  sleep 3; tail -n 2 ~/real_mm/progress.log 2>/dev/null; echo "started: $(pgrep -fc "^bash run_mm.sh") instance"' < /dev/null
echo "Status: bash real_mm_status.sh   Download: bash real_mm_fetch.sh"
