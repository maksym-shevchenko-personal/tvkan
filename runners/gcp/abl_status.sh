#!/usr/bin/env bash
ZONE=${ZONE:-us-central1-a}; VM=tvkan-abl
gcloud compute instances describe $VM --zone "$ZONE" --format="value(status)"
gcloud compute ssh --quiet $VM --zone "$ZONE" --command 'cd ~/abl/tvkan/results; tail -n 3 progress.log; echo "done: $(ls *__lam1__*.txt 2>/dev/null | wc -l)/380   FAILED: $(grep -c FAILED progress.log)"; ls ALL_DONE 2>/dev/null && cat ALL_DONE; uptime' 2>/dev/null || echo "(VM stopped: if it finished, run abl_fetch.sh)"
