#!/usr/bin/env bash
# Runs on the VM (started by the tvkan systemd service). Resumable: finished runs are skipped.
cd "$(dirname "$(readlink -f "$0")")/.."
W=${WORKERS:-$(nproc)}
PY=.venv/bin/python
echo "$(date -u +%F' '%H:%M) run_all: $W workers" >> results/progress.log
# 1) the 2x2 completion (TV-KAN without Occam, pykan with Occam), seeds 0-4
$PY run_shard.py --shards all --of 5 --methods tvsno,pykocc --seeds 5 --workers "$W" --out results
# 2) the main benchmark (TV-KAN, pykan, BIMT) up to 10 seeds
$PY run_shard.py --shards all --of 5 --methods tvs,pyk,bimt --seeds 10 --workers "$W" --out results
date -u > results/ALL_DONE
sudo systemctl disable tvkan >/dev/null 2>&1
sudo shutdown -h +2 "TV-KAN finished"      # stop the VM (a stopped VM costs only its disk); fetch.sh starts it again
