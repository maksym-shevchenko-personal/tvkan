#!/usr/bin/env bash
# quick health check of the running benchmark; writes results/diag.txt (and prints it)
cd "$(dirname "$(readlink -f "$0")")"
{
date; echo "== cpu"; nproc; lscpu | grep -E "Model name|^CPU\(s\)|Thread|MHz" ; uptime; free -g | head -2
echo "== benchmark processes (run_shard instances, then workers with their thread counts)"
pgrep -fa "$PWD/run_shard.py"
ps -eo pid,ppid,nlwp,pcpu,etime,args --sort=-pcpu | grep -E "tvs_run2|tvs_baselines" | grep -v grep
echo "== top CPU users"
ps -eo pid,user,pcpu,pmem,args --sort=-pcpu | head -15
echo "== python/torch"
.venv/bin/python -c "import torch, sys; print(sys.version.split()[0], torch.__version__, torch.backends.cpu.get_cpu_capability(), 'threads', torch.get_num_threads())"
} 2>&1 | tee results/diag.txt
