#!/usr/bin/env bash
# Delete the VM and its disk when the results are safely downloaded.
ZONE=${ZONE:-us-central1-a}
gcloud compute instances delete tvkan --zone "$ZONE"
