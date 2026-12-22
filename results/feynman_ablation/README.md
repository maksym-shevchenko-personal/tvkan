# Voting-off ablation (Table 6)

380 runs: TV-KAN v3 with all votes fixed to 1 (VOTING=0), with the Occam step (`v0occ`, ABLATE=2) and without it
(`v0`, ABLATE=0); sparsity weight x1, seeds 0-9, 19 Feynman formulas; `code/abl_shard.py`, started with
`runners/gcp/abl_start.sh` on a second VM `tvkan-abl` of the rerun's machine type (t2d-standard-8, AMD EPYC 7B13) with
the rerun's package versions (`machine.txt`, `pip_freeze.txt`). Layout as in `results/feynman_rerun/runs/`: result
logs, `json/`, `models/`, `edges/`. The other four rows of Table 6 come from the rerun's runs at x1.

`table6_10seeds.txt` (Table 6) and `table6_3seeds.txt` (seeds 0-2, the earlier design) are written by
`python code/ablation_table.py results/feynman_rerun/runs results/feynman_ablation [n_seeds]`.
