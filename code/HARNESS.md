# Harness history

The method file `tvs_kan.py` is the same in every state below (sha256 `ab7d5d76ddead906d60327942e89fe10ab82e474a210130da0136fc87f34cc80`).
Only the evaluation harness changed. `SHA256SUMS` lists the files of this folder as they are now; check with
`cd code && sha256sum -c SHA256SUMS`.

## The three states

| File | v3-mixed (tag `v3-mixed`, commit af86330) | rerun (the 2850 Feynman runs, real data) | now (this folder) |
|---|---|---|---|
| `tvs_kan.py` | `ab7d5d76…` | `ab7d5d76…` | `ab7d5d76…` |
| `run_shard.py` | `9d42f67c…` | `a7f4e394…` | `a7f4e394…` |
| `tvs_run.py` | `26c2891d…` | `26c2891d…` | `32aa9d5f…` |
| `tvs_run2.py` | `a88bec9b…` | `a9141700…` | `236c4405…` |
| `tvs_baselines.py` | `a2d04d48…` | `060a9269…` | `260eb3be…` |

The files of the rerun state are kept byte for byte in `real_data/results_rerun/` (the real-data part of the rerun
ran from a copy of the same code), with full sums:

```
a7f4e3944723664fbbaa890d081da022efc377c194aadaf42b28a026045a4599  run_shard.py
26c2891dacb1c76e374e953df2f0db96a343f4d41614f862dd848d403fb5d4a7  tvs_run.py
a91417009939fa7bd31e9ab6b22b31009f29c7ac21715e492bcf25bd0ef05d67  tvs_run2.py
060a9269e96fe8a52da2f0d49cee8b9a3761cf23940391a3843edad9ee9c5952  tvs_baselines.py
```

## v3-mixed → rerun (fixes; no change to training or evaluation)

- `run_shard.py`: the per-run JSON path is made absolute (the v3-mixed harness wrote it to a wrong path, so every log
  ended in a FileNotFoundError after the result line); each run also gets a model path and an edge-dump path; a run
  counts as finished only when its result line, JSON, model and edge file all exist and the log holds no traceback.
- `tvs_run2.py` (TV-KAN, pykan): after evaluation, `save_final` saves the trained network and its edge curves on
  256 training points. It only reads the model.
- `tvs_baselines.py` (BIMT-KAN): the same saving, after evaluation.

## rerun → now (additions for the later tests; inert for the Feynman and real-data runs)

- `tvs_run.py`: registers the synthetic 8–10-input tasks `X_*` from `new_tasks.py`; the voting schedule's end values
  (σ end 1, m max 3, q max 4) become environment knobs whose defaults are v3's values, so the schedule is unchanged
  unless `TV_SIGMA_END`, `TV_MMAX`, `TV_QMAX` are set (used only by the exploratory screening, `screen.py`).
- `tvs_run2.py`: `dseeds` gives the data seeds; for every task except `X_*` they are the fixed seeds 1, 2, 3 (and 11 for
  noise) of the frozen protocol. `relerr` is the old RMSE / std for one output and a per-output normalised error for
  several outputs. With several outputs the noise is scaled per output. `TV_NMSR` sets the NMS radius only when given.
  `X_*` tasks get the depth-3 network like the Feynman formulas.
- `tvs_baselines.py`: the same `dseeds`, `relerr` and `X_*` depth for BIMT-KAN.

For a two-input Feynman formula (one output, no noise, no knob set) the current harness takes the same data, network,
training and evaluation path as the rerun harness, so `run_shard.py` with the current code reproduces the rerun's
results up to floating-point differences between machines and package versions (`results/feynman_rerun/pip_freeze.txt`).

New files after the rerun: `analyze_tables.py`, `ext_refine.py`, `ext_shard.py`, `new_tasks.py`, `screen.py`,
`struct_metrics.py`.

## The old SHA256SUMS

The `SHA256SUMS` of tag `v3-mixed` predates the freeze: it lists `summary_all.py`, a development script that was never
committed, and sums of `tvs_run.py`, `tvs_run2.py` and `tvs_baselines.py` that match no committed version. Its line
for `tvs_kan.py` was correct. It is replaced by the current one.

## After the external audit (2026-12-21)

- `ext_refine.py`: the BIMT-KAN switch from the tanh grid to the data-range grid is decided on the VALIDATION error at
  5 intervals (kept if it changes by at most 1 %); before, the test error was used. On the 190 selected BIMT runs the
  test rule kept the switch in none and the validation rule keeps it in 3 (F_I.18.4 seeds 1 and 9, F_II.35.18 seed 0).
  Those 3 runs, and the 10 pykan + Occam runs on F_I.16.6 at the λ that the final tie rule selects (×0.3; they had been
  refined at ×3), were refined again with the current file in a 2-core container:
  `results/feynman_grid_ext/rerefine_2026-12-21/`. Their rows in `refine_at_selected_lambda.csv` were replaced.
- `analyze_tables.py`: the 2×2 McNemar header says 10 seeds (it said 5 while using 10); adds a formula-level sign test;
  adds `--with-I.18.4` beside `--with-I.40.1`. `results/feynman_tables/` holds its outputs, sensitivity runs included;
  `MISS` is now 0.
- Tables 4 and 6 now use models and runs of the single machine type. Table 4: `sym_check.py` (unchanged since the first
  check) on edge data recomputed from the rerun's saved models on all 2000 training points (`sym_edges_full.py`); the
  check itself ran in a 2-core cloud container; `results/symbolic_rerun/`. Table 6: the two voting-off variants (`abl_shard.py`, 380 runs on a second t2d-standard-8
  VM with the rerun's package versions) in `results/feynman_ablation/`, the other four rows from the rerun at λ ×1;
  `ablation_table.py` writes the table.
