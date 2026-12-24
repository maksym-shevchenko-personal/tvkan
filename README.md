# TV-KAN v3: tensor voting for structure discovery in Kolmogorov–Arnold networks

Code, frozen configuration and every per-run result behind the paper
"TV-KAN: Tensor Voting for Structure Discovery in Kolmogorov–Arnold Networks" (current text in `paper/`).

The method file `code/tvs_kan.py` is the frozen v3 (sha256 `ab7d5d76ddead906…`, full sums in `code/SHA256SUMS`,
configuration in `code/CONFIG.md`). It is byte-identical in every run reported here; only the evaluation harness changed:
`code/HARNESS.md` lists each change with the checksums of every harness state (`cd code && sha256sum -c SHA256SUMS`).

Tag `v3` marks the version used for the paper. Tag `v3-mixed` holds the earlier mixed-machine runs (`results/feynman/`),
whose harness wrote its per-run JSON to a wrong path and saved no models. The harness was fixed and every run repeated
on one machine type (Google Cloud t2d-standard-8, AMD EPYC 7B13): `results/feynman_rerun/` and `real_data/results_rerun/`.
All numbers in the paper come from that rerun.

## Layout

| Path | What |
|---|---|
| `paper/` | the current text of the paper (Markdown export, typeset PDF, Figure 1 and its data) and the build tools |
| `code/` | frozen method (`tvs_kan.py`), training harness (`tvs_run.py`, `tvs_run2.py`), baselines pykan and BIMT-KAN (`tvs_baselines.py`), the 19 held-out Feynman formulas (`feyn_tasks.py`), the resumable job runner (`run_shard.py`), grid extension (`ext_refine.py`, `ext_shard.py`), the 8–10-input tasks and their structure metrics (`new_tasks.py`, `struct_metrics.py`), the voting-knob screening (`screen.py`), the table scripts (`analyze.py`, `analyze_tables.py`) |
| `results/feynman_rerun/runs/` | the 2850 Feynman runs of the rerun: one `.txt` per run (result line `F_… <label> <seed> {dict}`), and in `json/`, `models/`, `edges/` the per-run JSON, trained model and edge dump; machine and package versions beside it |
| `results/feynman_grid_ext/` | every saved model refined by grid extension (5 → 10 → 20 → 50 intervals): per-run errors (`refine_at_selected_lambda.csv`) and Table 3 (`table3_validation_grid.csv`) |
| `results/feynman_tables/` | Tables 1, 2 and 5 at grid 5 and after grid extension, as printed and as JSON, written by `code/analyze_tables.py` (including the `--with-I.40.1` and `--with-I.18.4` sensitivity checks) |
| `results/feynman_ablation/` | Table 6: the two voting-off variants on Feynman (19 formulas × 10 seeds, λ ×1, grid 5) on a second `t2d-standard-8` VM, and `table6_10seeds.txt` |
| `results/symbolic_rerun/` | Table 4: symbolic recovery check on the rerun's saved models (seed 0, λ ×1, grid 5) |
| `results/x_tasks_base_selected_lambda.csv` | the 8–10-input structure tests (Appendix E): every method at its selected sparsity weight, with the structure metrics |
| `results/exploratory_voting_screen/` | exploratory 3-seed screening of the voting schedule on the 8–10-input tasks (not v3) |
| `results/feynman/` | the earlier mixed-machine runs of tag `v3-mixed` (superseded) |
| `real_data/code/` | real-data tests (pulsars, exoplanet transits, nuclear binding energies) with their input data |
| `real_data/results_rerun/` | the real-data rerun on one machine type (Table C1, z-scored inputs): logs, CV choices, final runs and models |
| `real_data/exploratory_minmax/` | exploratory rerun with inputs scaled to [−1, 1] (Table C1, second column of each method) |
| `real_data/results/` | real-data results of tag `v3-mixed` (superseded) |
| `real_data/mercury/` | Mercury's anomalous perihelion motion from Newcomb's transit timings (N-body fit, no KAN) |
| `real_data/pulsars_pre_freeze/` | the earlier, pre-freeze pulsar analysis (kept for the record) |
| `runners/` | the scripts used on the i7 server and on Google Cloud (`runners/gcp/`) |

Methods in file names: `tvs` TV-KAN v3, `tvsno` TV-KAN v3 without the Occam step, `pyk` pykan 0.2.8,
`pykocc` pykan + the same Occam step, `bimt` BIMT-KAN (wiring cost + repulsion, no voting).

## Reproduce

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r code/requirements.txt
cd code
python run_shard.py --list --of 5                                    # job list
python run_shard.py --shards all --of 5 --methods tvs,tvsno,pyk,pykocc,bimt --seeds 10 --workers 8 --out ../results/feynman_rerun/runs
mkdir -p /tmp/tables && cd /tmp/tables
python <repo>/code/analyze_tables.py <repo>/results/feynman_rerun/runs g5              # Tables 1, 2, 5 at grid 5
python <repo>/code/analyze_tables.py <repo>/results/feynman_rerun/runs ext             # after grid extension (as in the paper)
python <repo>/code/analyze_tables.py <repo>/results/feynman_rerun/runs ext --with-I.40.1   # sensitivity check of Section 6
python <repo>/code/analyze_tables.py <repo>/results/feynman_rerun/runs ext --with-I.18.4   # sensitivity check of Section 6
```
`analyze_tables.py` writes `summary_<mode>.json` into the current folder. Grid extension of the saved models:
`ext_shard.py` / `ext_refine.py` (see their docstrings and `runners/gcp/run_ext.sh`).
Real data: copy `code/*.py` next to `real_data/code/` (or set `PYTHONPATH=code`) and see the docstrings of
`psr_v3.py`, `cv_sel.py`, `final.py`, `tvsno.py` (pulsars) and `gen_v3.py` (transits, nuclei).
Paper PDF: `bash paper/tools/build_pdf.sh`.

## Protocol (Feynman held-out set)

19 two-variable dimensionless Feynman formulas (Liu, Table 2.10), inputs rescaled to [−1, 1], 2000 noise-free
points each for train, validation and test (identical across seeds and methods). Widths [2, 20, 10, 1] for all methods.
Each method's sparsity weight ×0.3 / ×1 / ×3 of its default, chosen per formula by median validation RMSE at grid 5
(ties go to the smaller weight). Every saved model is then refined by grid extension, and the grid is chosen per run
on validation. A run solves a formula when its absolute test RMSE is below 1e-2.

## Main results (10 seeds, 190 runs per method, after grid extension)

| | TV-KAN | TV-KAN without Occam | pykan | pykan + Occam | BIMT-KAN |
|---|---|---|---|---|---|
| Formulas solved | 19/19 | 19/19 | 19/19 | 19/19 | 19/19 |
| Runs solved | 186/190 | 184/190 | 163/190 | 159/190 | 188/190 |
| Median edges | 6 | 7 | 7.5 | 4 | 19.5 |
| Exact single-node structure (8 separable formulas) | 70/80 | 36/80 | 18/80 | 70/80 | 5/80 |
| Formulas where all seeds agree on solved | 15/19 | 14/19 | 5/19 | 7/19 | 17/19 |
| Runs sharing the formula's most common graph | 158/190 | 97/190 | 76/190 | 134/190 | 28/190 |
| Edge-count range across seeds, median / max | 1 / 7 | 4 / 8 | 7 / 15 | 3 / 9 | 16 / 31 |

Exact McNemar on solved runs: TV-KAN vs pykan 25:2 (p = 5.6×10⁻⁶); TV-KAN vs pykan + Occam 30:3 (p = 1.4×10⁻⁶);
TV-KAN vs BIMT 2:4 (p = 0.69).
Formula-level sign test on solved seeds per formula: TV-KAN vs pykan 14:2 (3 ties, p = 0.0042);
TV-KAN vs pykan + Occam 11:1 (7 ties, p = 0.0063); TV-KAN vs BIMT 1:3 (15 ties, p = 0.63).

Training time per run (one machine type, all three sparsity weights): TV-KAN 513 s, without Occam 275 s,
pykan 321 s, pykan + Occam 391 s, BIMT 346 s.

## Real data (frozen v3, settings chosen by validation or cross-validation)

On three noisy real data sets the frozen v3 finds networks 3–6× smaller than pykan with the right main dependencies,
but drops weak true inputs and loses accuracy; its pruning threshold and Occam tolerance were set on noise-free data.

| Data | Points | Finding (z-scored inputs) |
|---|---|---|
| Binary pulsars (ATNF 2.9.0), periastron advance | 40 | the 3 physical inputs kept in 5/10 seeds (6/10 without Occam) vs 9/10 for pykan; slope in log Pb −1.69 for all |
| Exoplanet transit duration (NASA Exoplanet Archive) | 837 | k kept in 4/10 seeds; median test error 0.020 dex vs 0.0075 for pykan |
| Nuclear binding energy per nucleon (AME2020) | 2484 | test RMS 191 keV (141 without Occam) vs 85 for pykan and 66 for the fitted mass formula |

## Data sources

ATNF Pulsar Catalogue v2.9.0 (Manchester et al. 2005); NASA Exoplanet Archive, table `ps`, default parameter sets of
transiting planets, retrieved 2026-12-09; AME2020 (Wang et al. 2021), `mass_1.mas20.txt` from the IAEA AMDC;
Newcomb (1882), Astron. Papers Am. Ephemeris I, transit timings transcribed in `real_data/mercury/mercury_transits.csv`.
