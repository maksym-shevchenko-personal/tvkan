"""Liu-style grid extension of an already trained, saved model (harness only; tvs_kan.py is not changed).

The model is loaded as saved at the end of its run (5 grid intervals), evaluated, then refined to 10, 20 and 50
intervals with a 100-step refit after each level. Every level records test and validation relative RMSE, so lambda and
the grid level can be chosen on validation data.

  TV-KAN / BIMT: each layer is replaced by a Spline with grid G in the same input mode; its coefficients are fitted by
    least squares to the old edge functions on 256 points spanning the layer's input range (as TVSKAN.to_range does),
    masks and votes unchanged; then 100 L-BFGS steps on all spline parameters and the output bias (as the pipeline's
    refit). BIMT models are first switched from the tanh grid to the data-range grid with to_range, so both methods
    are refined in the same mode; the switch is kept only if the 5-interval VALIDATION error changes by <= 1 %,
    otherwise BIMT is refined in tanh mode and flagged. (Before this change the check used the test error; see
    HARNESS.md.)
  pykan: a forward pass on the training inputs (refine() builds the new grid from the last cached inputs), then
    m.refine(G) and m.fit(LBFGS, 100 steps, update_grid=False), as in Liu et al.
  A level that raises an exception is recorded as failed, and so are the levels after it.

python ext_refine.py <model.pt> <task> <seed> <kind> <out.json>      (kind: tvs, tvsno, bimt, pyk, pykocc)"""
import copy
import json
import math
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for _i in (1, 5):                                       # model and output paths are taken before leaving the cwd
    if len(sys.argv) > _i: sys.argv[_i] = os.path.abspath(sys.argv[_i])
os.chdir(tempfile.mkdtemp(prefix="ext_refine_"))        # pykan writes checkpoints into ./model: keep each job apart
import torch
import torch.nn.functional as F
from tvs_kan import Spline
from tvs_run import data
from tvs_run2 import dseeds, noisy, relerr, lbfgs

LEVELS = [int(g) for g in os.environ.get("EXT_LEVELS", "5,10,20,50").split(",")]


@torch.no_grad()
def refine_tvskan(m, x, G, n=256):
    h = x
    for l, layer in enumerate(m.layers):
        new = Spline(layer.coef.shape[1], layer.coef.shape[0], grid=G, order=layer.order, squash=layer.squash)
        new.rng.copy_(layer.rng)
        lo, hi = h.min(0).values, h.max(0).values
        grid = torch.stack([torch.linspace(float(a), float(b), n) for a, b in zip(lo, hi)], 1)
        old = layer.edges(grid)                                      # (n, d_out, d_in)
        if layer.squash == "tanh":
            t = torch.tanh(grid); B = new.basis(t); S = F.silu(t)
        else:
            B = new.basis(grid / new.rng); S = F.silu(grid)
        for i in range(grid.shape[1]):
            A = torch.cat([B[:, i, :], S[:, i:i + 1]], 1)
            sol = torch.linalg.lstsq(A, old[:, :, i]).solution
            new.coef.data[:, i, :] = sol[:-1].T; new.base.data[:, i] = sol[-1]
        e = layer.edges(h); gv = m.votes(l) * getattr(m, f"mask{l}", torch.ones_like(m.votes(l)))
        h = (e * gv[None]).sum(-1)
        m.layers[l] = new


def refit_tvskan(m, xtr, ytr, steps=100):
    def closure(st):
        loss = ((m(xtr) - ytr) ** 2).mean(); m.zero_grad(); loss.backward(); return loss
    lbfgs([p for l in m.layers for p in l.parameters()] + [m.bias], closure, steps)


def main():
    path, task, seed, kind, out_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
    torch.set_num_threads(int(os.environ.get("THREADS", 1)))
    s_tr, s_te, s_va, s_no = dseeds(task, seed)
    xtr, ytr = data(task, 2000, s_tr); xte, yte = data(task, 2000, s_te); xva, yva = data(task, 2000, s_va)
    ytr = noisy(ytr, s_no)
    ck = torch.load(path, weights_only=False)
    res = {"task": task, "seed": seed, "kind": kind, "lamf": ck.get("lamf"), "model": os.path.basename(path), "levels": {}}
    t0 = time.time()
    if kind in ("pyk", "pykocc"):
        from kan import KAN
        m = KAN(width=ck["width"], grid=ck.get("grid", 5), k=ck.get("k", 3), auto_save=False, seed=0)
        m.load_state_dict(ck["state_dict"])
        ds = {"train_input": xtr, "train_label": ytr, "test_input": xte, "test_label": yte}
    else:
        m = ck["model"]
        if kind == "bimt" and any(getattr(l, "squash", "") == "tanh" for l in m.layers):
            before = relerr(m, xva, yva)                      # decided on validation, never on test
            m2 = copy.deepcopy(m); m2.to_range(xtr)
            after = relerr(m2, xva, yva)
            ok = math.isfinite(after) and abs(after - before) <= 0.01 * before
            res["bimt to_range"] = {"before": round(before, 6), "after": round(after, 6), "kept": ok}
            if ok:
                m = m2
    failed = None
    for G in LEVELS:
        if failed:
            res["levels"][str(G)] = {"failed": failed}; continue
        try:
            if G != LEVELS[0]:
                if kind in ("pyk", "pykocc"):
                    with torch.no_grad():
                        m(xtr)                                       # refine() reads the cached training inputs
                    m = m.refine(G); m.auto_save = False
                    m.fit(ds, opt="LBFGS", steps=100, log=10 ** 9, update_grid=False)
                else:
                    refine_tvskan(m, xtr, G)
                    refit_tvskan(m, xtr, ytr)
            te, va = relerr(m, xte, yte), relerr(m, xva, yva)
            if not (math.isfinite(te) and math.isfinite(va)):
                raise FloatingPointError("non-finite error")
            res["levels"][str(G)] = {"rel. RMSE": round(te, 6), "val RMSE": round(va, 6), "sec": round(time.time() - t0)}
        except Exception as e:                                       # recorded as not solved
            failed = f"{type(e).__name__}: {str(e)[:120]}"
            res["levels"][str(G)] = {"failed": failed}
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
