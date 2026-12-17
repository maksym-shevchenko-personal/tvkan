#!/usr/bin/env bash
# On the VM: CV selection (18 configs) then final runs (20 jobs), 8 workers; resumable. Stops the VM at the end.
cd "$(dirname "$(readlink -f "$0")")"
PY=${PY:-$HOME/tvkan_gcp/.venv/bin/python}; N=$(nproc)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
for i in $(seq 0 $((N-1))); do $PY cv_sel.py $i $N > cv_w$i.log 2>&1 & done; wait
for i in $(seq 0 $((N-1))); do $PY final.py $i $N > fin_w$i.log 2>&1 & done; wait
date -u > DONE
sudo shutdown -h +2 "pulsar runs finished"
