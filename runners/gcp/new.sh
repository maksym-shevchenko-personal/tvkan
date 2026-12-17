#!/usr/bin/env bash
# Cloud Shell: start the transit + AME tests on the VM (they wait for the pulsar runs to finish).   bash new.sh
set -e; ZONE=${ZONE:-us-central1-a}
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
gcloud compute scp --quiet --zone "$ZONE" newtests_v3.tgz tvkan:~
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command '
  rm -rf ~/newtests && mkdir ~/newtests && tar xzf ~/newtests_v3.tgz -C ~/newtests && cd ~/newtests
  setsid nohup bash run_new.sh > run.out 2>&1 < /dev/null & sleep 2; echo "new tests queued (start after the pulsar runs)"'
