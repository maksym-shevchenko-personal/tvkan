"""Recompute a saved model's edge data (dump_edges of tvs_run2.py) on all 2000 training points, for sym_check.py.
The run itself stores edge data on the first 256 training points only; the symbolic check of Table 4 fits each edge on
all 2000, as in its first version. The predictions agree with the stored 256-point files to 1e-4.

  python sym_edges_full.py <models dir> <out dir> [lamf] [seed]     (writes <kind>_<task>_<seed>.npz for tvs and pyk)
"""
import contextlib, glob, io, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tvs_run import data
from tvs_run2 import dseeds, dump_edges

src, out = sys.argv[1], sys.argv[2]; lam = sys.argv[3] if len(sys.argv) > 3 else "1"; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
os.makedirs(out, exist_ok=True)
for kind in ("tvs", "pyk"):
    for f in sorted(glob.glob(os.path.join(src, f"{kind}__*__lam{lam}__s{seed}.pt"))):
        task = os.path.basename(f).split("__")[1]
        xtr, _ = data(task, 2000, dseeds(task, seed)[0])
        ck = torch.load(f, weights_only=False)
        if kind == "tvs":
            m = ck["model"]
        else:
            from kan import KAN
            with contextlib.redirect_stdout(io.StringIO()):
                m = KAN(width=ck["width"], grid=ck.get("grid", 5), k=ck.get("k", 3), auto_save=False, seed=0)
                m.load_state_dict(ck["state_dict"])
        with torch.no_grad():
            dump_edges(kind, m, xtr, os.path.join(out, f"{kind}_{task}_{seed}.npz"))
