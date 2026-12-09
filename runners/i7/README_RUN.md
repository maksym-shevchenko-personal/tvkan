# TV-KAN v3 — Feynman benchmark (held-out), distributed run

19 two-variable dimensionless Feynman formulas (Liu, thesis Table 2.10) x 3 methods (TV-KAN v3, pykan, BIMT-KAN)
x 3 sparsity weights (x0.3, x1, x3 of each method's default) x 20 seeds = **3420 runs, ~330 CPU-hours**.
The method code `tvs_kan.py` is the frozen v3 (sha256 starts `ab7d5d76ddead906`; see SHA256SUMS).

The job list is identical on every machine and split into 24 shards (~14 CPU-hours each). Give each machine its own
shard numbers; never run the same shard on two machines at once.

## i7-7700 (Ubuntu 24.04), this folder on the share
```
cd /path/to/this/folder
bash run_i7.sh            # first start: creates .venv, installs torch (CPU) + pykan (~1 GB), then runs in the background
tail -f results/progress.log
bash stop_i7.sh           # stop; run_i7.sh again continues (finished runs are skipped)
```
8 parallel processes by default (`WORKERS=6 bash run_i7.sh` for fewer). If `python3 -m venv` fails:
`sudo apt install python3-venv`.

## Setup (once per machine)
Python 3.10+:
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python run_shard.py --list --of 24          # check: 3420 jobs
```

## Run
`--workers` = number of physical cores (hyper-threads add little here).
```
python run_shard.py --shards 0,1,2,3,4,5,6,7,8,9,10,11,12,13 --of 24 --workers 10 --out results   # 12-core machine
python run_shard.py --shards 14,15,16,17 --of 24 --workers 4 --out results                           # i7-7700
```
Results go to `results/` (one small .txt per run). If a run is interrupted, start the same command again:
finished runs are skipped. A Windows command prompt works the same way (use `python` from the environment you installed into).

## Kaggle (CPU notebook, 4 cores, 12 h per session)
1. Upload this zip as a Kaggle Dataset (private).
2. New notebook -> Settings: Accelerator **None** (CPU), Internet **On** (needed for `pip install pykan`; Kaggle asks for phone verification).
3. One cell:
```
!pip install -q pykan==0.2.8
!cp -r /kaggle/input/<your-dataset-name>/* /kaggle/working/
%cd /kaggle/working
!python run_shard.py --shards 18,19,20 --of 24 --workers 4 --out results
```
4. "Save Version" -> "Save & Run All" (runs in the background, the browser can be closed). ~3 shards fit in 12 h.
   Afterwards download the version's output `results/` folder.

## Collect
Put all `results*` folders in one place and send them to Claude (or run `python merge_results.py results_a results_b ...`).
