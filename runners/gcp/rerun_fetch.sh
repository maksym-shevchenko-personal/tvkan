#!/usr/bin/env bash
# Cloud Shell: download everything (starts a stopped VM first).   bash rerun_fetch.sh
set -e; ZONE=${ZONE:-us-central1-a}
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command 'cd ~ && tar czf ~/rerun_results.tgz --exclude="*.part" --exclude="model" rerun && ls -la ~/rerun_results.tgz'
gcloud compute scp --quiet --zone "$ZONE" tvkan:~/rerun_results.tgz .
cloudshell download rerun_results.tgz 2>/dev/null || echo "download rerun_results.tgz from the Cloud Shell menu (More > Download)"
