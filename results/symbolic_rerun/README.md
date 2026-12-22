# Symbolic check on the rerun's models (Table 4)

Seed 0, sparsity weight x1, grid 5 (before grid extension); TV-KAN with the Occam step, plain pykan.
Edge data recomputed on the 2000 training points with `code/sym_edges_full.py`, then `code/sym_check.py 0 tvs|pyk`
(the same procedure and file as the first, mixed-machine check), run in a 2-core cloud container.

| | exact (< 1e-4) | approximate (< 1e-2) | not recovered |
|---|---|---|---|
| TV-KAN | 3 (I.16.6, I.27.6, II.38.3) | 10 | 6 |
| pykan | 1 (I.16.6) | 9 | 9 |

Earlier mixed-machine models: TV-KAN 5 / 8 / 6 (also I.40.1, III.10.19), pykan 2 / 6 / 11 (also I.27.6).
`*_256points.txt`: the same check on the run's stored 256-point edge files (TV-KAN 3 / 10 / 6, pykan 1 / 7 / 11).
