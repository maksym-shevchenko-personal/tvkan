#!/usr/bin/env bash
# Cloud Shell: download the pulsar results (starts a stopped VM first).   bash star_fetch.sh
set -e; ZONE=${ZONE:-us-central1-a}
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command 'cd ~/star_v3 && tar czf ~/star_results.tgz cv final cv_choice.json *.log run.out DONE 2>/dev/null; ls -la ~/star_results.tgz'
gcloud compute scp --quiet --zone "$ZONE" tvkan:~/star_results.tgz .
cloudshell download star_results.tgz 2>/dev/null || echo "download star_results.tgz from the Cloud Shell menu (More > Download)"
