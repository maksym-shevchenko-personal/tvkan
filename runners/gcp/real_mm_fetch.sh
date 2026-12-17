#!/usr/bin/env bash
set -e; ZONE=${ZONE:-us-central1-a}
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command "cd ~ && tar czf real_mm_results.tgz --exclude='real_mm/*.py' --exclude='*.pt' --exclude='real_mm/model' real_mm && ls -la real_mm_results.tgz"
gcloud compute scp --quiet --zone "$ZONE" tvkan:~/real_mm_results.tgz .
cloudshell download real_mm_results.tgz 2>/dev/null || echo "download real_mm_results.tgz from the Cloud Shell menu (More > Download)"
