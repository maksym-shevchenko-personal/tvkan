#!/usr/bin/env bash
# Cloud Shell: download everything finished so far, without stopping the runs.
#   bash ext_fetch.sh              all results (X_* tasks and Feynman grid extension)
#   bash ext_fetch.sh X_shared     one task only (a few MB)
set -e; ZONE=${ZONE:-us-central1-a}; T=${1:-}
S=$(gcloud compute instances describe tvkan --zone "$ZONE" --format="value(status)")
if [ "$S" != RUNNING ]; then gcloud compute instances start tvkan --zone "$ZONE"; sleep 45; fi
NAME=ext_results${T:+_$T}.tgz
SEL=${T:+tasks/$T}; SEL=${SEL:-.}
gcloud compute ssh --quiet tvkan --zone "$ZONE" --command "cd ~/ext && tar czf ~/$NAME --exclude='*.part' --exclude='.work_*' --exclude='*.npz' --exclude='model' \$(ls -d progress.log weak_eps.txt machine.txt DONE_* 2>/dev/null) $SEL && ls -la ~/$NAME"
gcloud compute scp --quiet --zone "$ZONE" tvkan:~/$NAME .
cloudshell download $NAME 2>/dev/null || echo "download $NAME from the Cloud Shell menu (More > Download)"
