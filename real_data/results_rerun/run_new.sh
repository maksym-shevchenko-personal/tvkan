#!/usr/bin/env bash
# On the VM: transit and AME tests (selection on validation, then 10 seeds), all cores; resumable; stops the VM at the end.
cd "$(dirname "$(readlink -f "$0")")"
PY=${PY:-$HOME/venv/bin/python}; N=$(nproc)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
if [ -d ~/star_v3 ]; then while [ ! -f ~/star_v3/DONE ]; do sleep 60; done; fi   # after the pulsar runs
sleep 5; sudo shutdown -c 2>/dev/null || true                                       # cancel the pulsar run's shutdown
for D in transit ame; do for PH in sel final; do
  for i in $(seq 0 $((N-1))); do $PY gen_v3.py $D $PH $i $N >> log_${D}_${PH}_$i.txt 2>&1 & done; wait
done; done
date -u > DONE
sudo shutdown -h +2 "new tests finished"
