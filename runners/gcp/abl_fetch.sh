#!/usr/bin/env bash
# Cloud Shell: download the results (starts the stopped VM, packs, downloads, stops it again).
set -e; ZONE=${ZONE:-us-central1-a}; VM=tvkan-abl
S=$(gcloud compute instances describe $VM --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start $VM --zone "$ZONE"; sleep 45; fi
gcloud compute ssh --quiet $VM --zone "$ZONE" --command 'sudo systemctl stop tvkan-abl 2>/dev/null || true; cd ~/abl/tvkan && tar czf ~/abl_results.tgz --exclude="*.part" results && ls -la ~/abl_results.tgz'
gcloud compute scp --quiet --zone "$ZONE" $VM:~/abl_results.tgz .
gcloud compute instances stop $VM --zone "$ZONE" --quiet
cloudshell download abl_results.tgz 2>/dev/null || echo "download abl_results.tgz from the Cloud Shell menu (More > Download)"
echo "When the results are safe:  gcloud compute instances delete $VM --zone $ZONE"
