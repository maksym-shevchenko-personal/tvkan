#!/usr/bin/env bash
# Run in Google Cloud Shell, in the folder where tvkan_gcp.tgz was uploaded:   bash start.sh
set -e
ZONE=${ZONE:-us-central1-a}
P=$(gcloud config get-value project 2>/dev/null)
[ -n "$P" ] || { echo "No project selected: gcloud config set project <PROJECT_ID>"; exit 1; }
echo "project $P, zone $ZONE"
if ! gcloud services list --enabled --filter=name:compute.googleapis.com --format="value(name)" 2>/dev/null | grep -q compute; then
  for i in 1 2 3 4 5 6; do   # a new project enables many APIs at once and can hit a per-minute limit: wait and retry
    gcloud services enable compute.googleapis.com && break
    echo "retry in 60 s ($i/6)"; sleep 60
  done
fi
if ! gcloud compute instances describe tvkan --zone "$ZONE" >/dev/null 2>&1; then
  gcloud compute instances create tvkan --zone "$ZONE" --machine-type t2d-standard-8 \
      --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud --boot-disk-size 30GB \
  || { echo "t2d not available here: trying n2d-standard-8";
       gcloud compute instances create tvkan --zone "$ZONE" --machine-type n2d-standard-8 \
          --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud --boot-disk-size 30GB; }
  sleep 40
fi
gcloud compute scp --quiet --zone "$ZONE" tvkan_gcp.tgz tvkan:~
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command "tar xzf tvkan_gcp.tgz && bash tvkan_gcp/gcp/vm_setup.sh"
echo; echo "Started. Status:  bash status.sh     Results:  bash fetch.sh"
