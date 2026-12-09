# TV-KAN v3: tensor voting for structure discovery in Kolmogorov–Arnold networks

Code, frozen configuration and every per-run result behind the paper draft
"TV-KAN: Tensor Voting for Structure Discovery in Kolmogorov–Arnold Networks".

The method file `code/tvs_kan.py` is the frozen v3 (sha256 `ab7d5d76ddead906…`, full sums in `code/SHA256SUMS`,
configuration in `code/CONFIG.md`). It is byte-identical in every run reported here; only the evaluation harness changed.

## Layout

| Path | What |
|---|---|
| `code/` | frozen method (`tvs_kan.py`), training harness (`tvs_run.py`, `tvs_run2.py`), baselines pykan and BIMT-KAN (`tvs_baselines.py`), the 19 held-out Feynman formulas (`feyn_tasks.py`), the resumable job runner (`run_shard.py`), the table script (`analyze.py`) |
| `results/feynman/runs/` | one file per run: `<method>__F_<formula>__lam<multiplier>__s<seed>.txt`, result line `F_… <label> <seed> {dict}` |
| `results/feynman/summary.json` | all paper tables, written by `code/analyze.py` |
| `real_data/code/` | real-data tests (pulsars, exoplanet transits, nuclear binding energies) with their input data |
| `real_data/results/` | per-run results of the real-data tests |
| `real_data/mercury/` | Mercury's anomalous perihelion motion from Newcomb's transit timings (N-body fit, no KAN) |
| `real_data/pulsars_pre_freeze/` | the earlier, pre-freeze pulsar analysis (kept for the record; superseded by the v3 rerun) |
| `runners/` | the scripts used on the i7 server and on Google Cloud |

Methods in file names: `tvs` TV-KAN v3, `tvsno` TV-KAN v3 without the Occam step, `pyk` pykan 0.2.8,
`pykocc` pykan + the same Occam step, `bimt` BIMT-KAN (wiring cost + repulsion, no voting).

## Reproduce

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r code/requirements.txt
cd code
python run_shard.py --list --of 5                                    # job list
python run_shard.py --shards all --of 5 --methods tvs,pyk,bimt --seeds 10 --workers 8 --out ../results/feynman/runs
python run_shard.py --shards all --of 5 --methods tvsno,pykocc --seeds 5  --workers 8 --out ../results/feynman/runs
python analyze.py ../results/feynman/runs                            # tables; finished runs are skipped above
```
Real data: copy `code/*.py` next to `real_data/code/` (or set `PYTHONPATH=code`) and see the docstrings of
`psr_v3.py`, `cv_sel.py`, `final.py`, `tvsno.py` (pulsars) and `gen_v3.py` (transits, nuclei).

## Protocol (Feynman held-out set)

19 two-variable dimensionless Feynman formulas (Liu, Table 2.10), inputs rescaled to [−1, 1], 2000 noise-free
points each for train, validation and test (identical across seeds and methods). Widths [2, 20, 10, 1] for all methods.
Each method's sparsity weight ×0.3 / ×1 / ×3 of its default, chosen per formula by median validation RMSE.
A run solves a formula when its absolute test RMSE is below 1e-2.

## Main results

10 seeds (190 runs per method):

| | TV-KAN | pykan | BIMT-KAN |
|---|---|---|---|
| Formulas solved | 18/19 | 19/19 | 19/19 |
| Runs solved | 174/190 | 154/190 | 184/190 |
| Median edges | 6 | 7.5 | 18.5 |
| Exact single-node structure (8 separable formulas) | 68/80 | 19/80 | 4/80 |
| Runs sharing the formula's most common graph | 153/190 | 77/190 | 30/190 |
| Edge-count range across seeds, median | 1 | 8 | 15 |

McNemar on solved runs: TV-KAN vs pykan 25:5 (p = 0.0003); TV-KAN vs BIMT 0:10 (p = 0.002).

2×2 at 5 seeds (95 runs each): voting is the source of reliability, the Occam step of compression, for either method.

| | TV-KAN | TV-KAN without Occam | pykan | pykan + Occam | BIMT-KAN |
|---|---|---|---|---|---|
| Runs solved | 87 | 89 | 76 | 74 | 92 |
| Median edges | 6 | 7 | 7 | 4 | 19 |
| Exact structure | 35/40 | 17/40 | 10/40 | 33/40 | 2/40 |
| Formulas where all seeds agree on solved | 17/19 | 18/19 | 9/19 | 11/19 | 18/19 |

Training time per run on one machine (Google Cloud t2d, all sparsity weights): TV-KAN 470 s, without Occam 271 s,
pykan 287 s, pykan + Occam 390 s, BIMT 300 s. Seeds 0–6 of the main methods ran on an i7-7700, the rest on Google Cloud.

## Real data (frozen v3, settings chosen by validation or cross-validation)

On three noisy real data sets the frozen v3 finds networks 3–6× smaller than pykan with the right main dependencies,
but drops weak true inputs and loses accuracy; its pruning threshold and Occam tolerance were set on noise-free data.

| Data | Points | Finding |
|---|---|---|
| Binary pulsars (ATNF 2.9.0), periastron advance | 40 | right inputs in 5/10 seeds (6/10 without Occam) vs 9/10 for pykan; slope in log Pb −1.69 for all |
| Exoplanet transit duration (NASA Exoplanet Archive) | 837 | log P, log a/R* linear and b quadratic as in the formula; k dropped in 6/10 seeds; median test error 0.020 dex vs 0.0075 for pykan |
| Nuclear binding energy per nucleon (AME2020) | 2484 | collapses to one hidden node in 5/10 seeds; test RMS 191 keV (141 without Occam) vs 85 for pykan and 66 for the fitted Weizsäcker formula |

## Data sources

ATNF Pulsar Catalogue v2.9.0 (Manchester et al. 2005); NASA Exoplanet Archive, table `ps`, default parameter sets of
transiting planets, retrieved 2026-12-09; AME2020 (Wang et al. 2021), `mass_1.mas20.txt` from the IAEA AMDC;
Newcomb (1882), Astron. Papers Am. Ephemeris I, transit timings transcribed in `real_data/mercury/mercury_transits.csv`.
