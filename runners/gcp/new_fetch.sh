#!/usr/bin/env bash
# Cloud Shell: download pulsar + new-test results (starts a stopped VM first).   bash new_fetch.sh
set -e; ZONE=${ZONE:-us-central1-a}
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command 'cd ~ && tar czf ~/all_results.tgz star_v3/cv star_v3/final star_v3/cv_choice.json star_v3/*.log newtests/out_* newtests/log_* 2>/dev/null; ls -la ~/all_results.tgz'
gcloud compute scp --quiet --zone "$ZONE" tvkan:~/all_results.tgz .
cloudshell download all_results.tgz 2>/dev/null || echo "download all_results.tgz from the Cloud Shell menu (More > Download)"
