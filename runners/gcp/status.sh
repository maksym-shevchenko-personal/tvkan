#!/usr/bin/env bash
ZONE=${ZONE:-us-central1-a}
gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)"
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command 'cd tvkan_gcp/results; tail -n 4 progress.log; echo "result files: $(ls *.txt | wc -l)   FAILED lines: $(grep -c FAILED progress.log)"; ls ALL_DONE 2>/dev/null && cat ALL_DONE; uptime' 2>/dev/null || echo "(VM is stopped: if ALL_DONE, run fetch.sh)"
