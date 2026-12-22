#!/usr/bin/env bash
# On the VM (systemd service tvkan-abl). Resumable. Stops the VM when all 380 runs are done.
cd "$(dirname "$(readlink -f "$0")")"
mkdir -p results; echo "$(date -u +%F' '%H:%M) start, $(nproc) workers" >> results/progress.log
~/venv/bin/python code/abl_shard.py --workers "$(nproc)" --out results
lscpu | grep "Model name" > results/machine.txt; ~/venv/bin/pip freeze > results/pip_freeze.txt
n=$(ls results/*.txt 2>/dev/null | grep -c "__lam1__"); echo "$(date -u +%F' '%H:%M) finished, $n result files" >> results/progress.log
if [ "$n" -ge 380 ]; then date -u > results/ALL_DONE; sudo systemctl disable tvkan-abl >/dev/null 2>&1; sudo shutdown -h +2 "ablation finished"; fi
