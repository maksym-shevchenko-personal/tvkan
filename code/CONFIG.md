# TV-KAN v3 — frozen 2026-12-05 (no changes after this point; evaluate on held-out tasks)
Run: SAL=attr TENS=raw NMS=attr PTHR=0.03 BAKE=1 ABLATE=2 ASTEPS=60 ATOL=0.03 TWOPHASE=1 WIDE=20 THREADS=1 python tvs_run2.py tvs <tasks>
- structure search: tanh-grid splines, tensor annealing (sigma 3->1, m 0->3, NMS q), 200 L-BFGS steps, lam=1e-3
- node tensors weighted by raw edge saliency; NMS node score and pruning by per-output attribution (thr 0.03)
- votes baked into edge functions after pruning; projection to data-range grid (to_range); refit 100 steps
- Occam step: per hidden node (least important first) delete, or merge into the most correlated node sharing an input/output;
  60-step refit; accept if normalised error <= max(1.5 x before, before + 0.03); final refit 100 steps
Developed on: exp_sin, two_sums, distractors, sparse10, gauss_cos, bimt_indep, bimt_share, bimt_comp (= development set, NOT a test set)
