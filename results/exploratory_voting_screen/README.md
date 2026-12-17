# Exploratory (not part of v3): voting-knob screening on the X_* tasks, 2026-12-14

Frozen v3 method file (tvs_kan.py sha256 ab7d5d76ddead906); harness knobs only (`code/screen.py`, `TV_*` variables in
`code/tvs_run.py` and `code/tvs_run2.py`; without them the harness is bit-identical to v3, checked on F_II.38.3 and on
all five tasks below, where the `tanh/base` runs reproduce queues A–B exactly). TV-KAN without the Occam step,
lambda x1, noise-free, seeds 0–2, grid 5, no grid extension; GCP t2d-standard-8. One knob changed per variant:
m1 = stick sharpness max 3 -> 1; q2 = NMS exponent max 4 -> 2; r05 = NMS radius 1 -> 0.5; s2 = final sigma 1 -> 2.
Grids: tanh (v3) and range (data-range grid from the start). 150 runs, `screen_runs.csv`.

These tasks were the held-out test of v3; tuning on them makes them development tasks for any next version.

Solved runs (rel. RMSE < 0.01) on the four target tasks (X_shared, X_ring, X_link_c0.2, X_link_c0.5; 12 runs each):

| knob | tanh grid | range grid |
|---|---|---|
| base (v3) | 1 | 1 |
| m1 | 3 | 2 |
| q2 | 2 | 1 |
| r05 | 4 | 3 |
| s2 | 6 | 4 |

tanh grid, rel. RMSE per seed (0, 1, 2):

| task | base | m1 | q2 | r05 | s2 |
|---|---|---|---|---|---|
| X_shared | 0.0056, 0.0127, 0.1206 | 0.0053, 0.0125, 0.1212 | 0.0056, 0.0132, 0.1210 | 0.0058, 0.0121, 0.0053 | 0.0056, 0.0065, 0.0057 |
| X_link_c0.5 | 0.0407, 0.3053, 0.1844 | 0.0041, 0.0027, 0.2876 | 0.0044, 0.2066, 0.2877 | 0.0029, 0.2241, 0.2880 | 0.0030, 0.0030, 0.0031 |
| X_link_c0.2 | 0.0690, 0.0168, 0.0704 | 0.0154, 0.0168, 0.0173 | 0.0858, 0.0855, 0.0172 | 0.0031, 0.0855, 0.0860 | 0.0156, 0.0863, 0.0704 |
| X_ring | 0.447, 1.015, 0.540 | 0.369, 0.939, 0.361 | 0.451, 0.984, 0.377 | 0.360, 0.869, 0.433 | 0.664, 0.797, 0.723 |
| X_modules | 0.0029, 0.0028, 0.0030 | 0.0029, 0.0031, 0.0029 | 0.0028, 0.0028, 0.0031 | 0.0028, 0.0029, 0.0031 | 0.0007, 0.0030, 0.0036 |

Reading (3 seeds: orientation, not statistics): a longer edge reach at the end of annealing (final sigma 2) fixes the
shared feature (3/3) and the c = 0.5 link (3/3) and breaks nothing on X_modules; a softer stick (m = 1) finds the
c = 0.2 link in 3/3 seeds at the right strength (0.90 c) but not to the accuracy threshold; the NMS exponent barely
matters; no knob fixes the ring. The data-range grid does not help on these tasks (inputs already in [-1, 1]) and hurts
the shared feature. Status: TODO, next screening step (combinations, prune threshold for the ring) to discuss.
