"""Table 3 data: per formula, after grid extension, for TV-KAN (with the Occam step), pykan and BIMT-KAN.

Reads results/feynman_grid_ext/refine_at_selected_lambda.csv (one row per run and grid level, at the sparsity weight
chosen on validation). For each run the grid level with the lowest validation error is kept. Per formula and method:
runs solved (abs. test RMSE < 1e-2), fewest and median edges over the solving runs, median abs. test RMSE over all
10 runs. Writes table3_validation_grid.csv beside the input.

  python table3_csv.py [path/to/refine_at_selected_lambda.csv]
"""
import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from feyn_tasks import FEYN

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "feynman_grid_ext", "refine_at_selected_lambda.csv")
d = pd.read_csv(src).reset_index(drop=True)
sel = d.loc[d.groupby(["kind", "task", "seed"]).val.idxmin()]
rows = []
for k in FEYN:
    r = {"formula": k}
    for kind, pre in (("tvs", "tvkan"), ("pyk", "pykan"), ("bimt", "bimt")):
        x = sel[(sel.kind == kind) & (sel.task == "F_" + k)]
        s = x[x.solved.astype(bool)]
        r.update({f"{pre}_solved": int(len(s)), f"{pre}_edges_min_solving": int(s.edges.min()) if len(s) else "",
                  f"{pre}_edges_median_solving": float(s.edges.median()) if len(s) else "",
                  f"{pre}_median_abs_rmse": float(x.abs_err.median())})
    rows.append(r)
out = os.path.join(os.path.dirname(os.path.abspath(src)), "table3_validation_grid.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print("wrote", out)
