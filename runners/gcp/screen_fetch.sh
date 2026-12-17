#!/usr/bin/env bash
# Cloud Shell: download the voting-knob screening results (~/screen), finished runs only, without stopping anything.
set -e; ZONE=${ZONE:-us-central1-a}
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command "cd ~ && tar czf ~/screen_results.tgz --exclude='*.part' --exclude='.work_*' screen && ls -la ~/screen_results.tgz"
gcloud compute scp --quiet --zone "$ZONE" tvkan:~/screen_results.tgz .
cloudshell download screen_results.tgz 2>/dev/null || echo "download screen_results.tgz from the Cloud Shell menu (More > Download)"
