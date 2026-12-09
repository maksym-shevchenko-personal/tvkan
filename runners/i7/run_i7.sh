#!/usr/bin/env bash
# TV-KAN v3 Feynman benchmark on this machine (Ubuntu): all 3420 runs, resumable.
#   bash run_i7.sh          start in the background (safe to log out / close the terminal)
#   bash run_i7.sh fg       run in the foreground
#   bash stop_i7.sh         stop;  starting again continues where it stopped (finished runs are skipped)
# Progress: tail -f results/progress.log
set -e
cd "$(dirname "$(readlink -f "$0")")"
WORKERS=${WORKERS:-8}

if [ ! -f .venv/ok ]; then
  echo "=== creating the Python environment in $PWD/.venv"
  python3 -m venv .venv || { echo "python3-venv missing:  sudo apt install python3-venv  and run again"; exit 1; }
  .venv/bin/pip install -U pip
  .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install -r requirements.txt
  .venv/bin/python -c "import torch, kan; print('torch', torch.__version__, 'ok')"
  touch .venv/ok
fi

if pgrep -f "$PWD/run_shard.py" >/dev/null; then echo "already running: tail -f results/progress.log"; exit 0; fi
CMD=(.venv/bin/python "$PWD/run_shard.py" --shards all --of 24 --workers "$WORKERS" --out results)
INH=()   # keep the machine awake while it runs, if systemd lets this user do that
if command -v systemd-inhibit >/dev/null && systemd-inhibit --what=sleep:idle --who=tvkan --why=test true 2>/dev/null; then
  INH=(systemd-inhibit --what=sleep:idle --who=tvkan --why="TV-KAN benchmark")
else
  echo "note: could not block sleep; disable suspend in the power settings while this runs"
fi
mkdir -p results
if [ "$1" = fg ]; then exec "${INH[@]}" "${CMD[@]}"; fi
nohup setsid "${INH[@]}" "${CMD[@]}" >> results/run.out 2>&1 < /dev/null &
sleep 3
echo "started. progress: tail -f $PWD/results/progress.log   stop: bash stop_i7.sh"
tail -n 3 results/progress.log 2>/dev/null || true
