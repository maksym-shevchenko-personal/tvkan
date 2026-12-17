#!/usr/bin/env bash
# Runs the queues listed in ~/ext_queues (written by ext.sh): A,B,C,D, and E = voting-knob screening (screen.py,
# results in ~/screen). Resumable.
cd "$(dirname "$(readlink -f "$0")")/code"
N=$(nproc --all); PY=$HOME/venv/bin/python; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1 EXT_OUT=$HOME/ext FEYN_MODELS=$HOME/rerun/feynman/models
mkdir -p $EXT_OUT; Q=$(cat $HOME/ext_queues 2>/dev/null || echo A,B,C,D)
$PY -m pip freeze > $EXT_OUT/pip_freeze.txt; lscpu | grep "Model name" > $EXT_OUT/machine.txt
echo "$(date -u +%F' '%T) start queues $Q on $N workers, tvs_kan.py $(sha256sum tvs_kan.py | cut -c1-16)" >> $EXT_OUT/progress.log
for q in ${Q//,/ }; do
  if [ "$q" = E ]; then $PY screen.py $HOME/screen --workers $N; else $PY ext_shard.py --queues "$q" --workers $N; fi
done
echo "$(date -u +%F' '%T) finished queues $Q" >> $EXT_OUT/progress.log
sudo systemctl disable tvkan-ext >/dev/null 2>&1
sudo shutdown -h +2 "TV-KAN ext queues $Q finished"
