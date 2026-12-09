#!/usr/bin/env bash
# stop the benchmark and its worker processes; unfinished runs are redone on the next start
cd "$(dirname "$(readlink -f "$0")")"
pkill -f "$PWD/run_shard.py" || true
pkill -f "$PWD/tvs_run2.py" || true
pkill -f "$PWD/tvs_baselines.py" || true
sleep 2; pgrep -fa "$PWD/(run_shard|tvs_run2|tvs_baselines)" || echo "stopped"
