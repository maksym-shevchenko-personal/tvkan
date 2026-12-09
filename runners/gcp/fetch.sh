#!/usr/bin/env bash
# Pack the results on the VM and download them through Cloud Shell (starts a stopped VM first).
set -e
ZONE=${ZONE:-us-central1-a}
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 40; fi
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command 'cd tvkan_gcp && tar czf ~/tvkan_results.tgz --exclude="*.part" results'
gcloud compute scp --quiet --zone "$ZONE" tvkan:~/tvkan_results.tgz .
cloudshell download tvkan_results.tgz 2>/dev/null || echo "download tvkan_results.tgz from the Cloud Shell menu (More > Download)"
