"""Baselines in the SAME framework as TVS-KAN (same edges, placement, L-BFGS, prune at 5% saliency, refit):
  bimt      : B-spline edges, no voting, BIMT wiring cost  lam_w * sum(length x strength), learnable heights
  cheb_l1   : Chebyshev edges, no voting, plain L1 on coefficients (a ChebyKAN with magnitude pruning)
  cheb_tvs  : Chebyshev edges WITH tensor voting + NMS (is voting basis-independent?)
python tvs_baselines.py <method> [task ...]   env WIDE, SEEDS"""
import json, sys, time, os
os.makedirs("model", exist_ok=True)
import torch
from tvs_kan import TVSKAN
from tvs_run import TASKS, data, anneal, structure


def dseeds(task, seed):
    """Same as tvs_run2.dseeds: X_* tasks draw their data per model seed; every other task keeps seeds 1, 2, 3."""
    if task.startswith("X_"):
        b = 1000 + 10 * seed
        return b + 1, b + 2, b + 3, 11 + 1000 + seed
    return 1, 2, 3, 11


def relerr(m, x, y):
    """Same as tvs_run2.relerr: one output RMSE / std; several outputs the per-output normalised error."""
    with torch.no_grad():
        if y.shape[1] > 1:
            return float((((m(x) - y) ** 2).mean(0) / y.var(0)).mean().sqrt())
        return float(((m(x) - y) ** 2).mean().sqrt() / y.std())


def relerr_each(m, x, y):
    with torch.no_grad():
        return [round(float(v), 4) for v in (((m(x) - y) ** 2).mean(0).sqrt() / y.std(0))]
torch.set_num_threads(int(__import__("os").environ.get("THREADS", 2)))
WIDE = int(os.environ.get("WIDE", 20)); SQUASH = os.environ.get("SQUASH", "tanh")


def run(method, task, widths, seed, lam=float(os.environ.get("LAM", 1e-3)), lam_w=float(os.environ.get("LAMW", 1e-2))):
    lamf = float(os.environ.get("LAMF", 1.0)); lam, lam_w = lam * lamf, lam_w * lamf   # lambda grid: both sparsity terms
    s_tr, s_te, s_va, _ = dseeds(task, seed)     # X_* tasks: data drawn per model seed (noise-free: BIMT runs without noise)
    xtr, ytr = data(task, 2000, s_tr); xte, yte = data(task, 2000, s_te)
    if int(os.environ.get("YSTD", 0)):   # each output standardised (train statistics)
        _mu, _sd = ytr.mean(0, keepdim=True), ytr.std(0, keepdim=True); ytr = (ytr - _mu) / _sd; yte = (yte - _mu) / _sd
    torch.manual_seed(seed)
    m = TVSKAN(widths, seed=seed, init="permuted", basis="cheb" if method.startswith("cheb") else "spline",
               voting=(method == "cheb_tvs"), squash=SQUASH)
    if SQUASH == "range": m.update_ranges(xtr)
    def closure(st):
        if m.voting:
            anneal(m, st / 200)
        loss = ((m(xtr) - ytr) ** 2).mean() + lam * sum(l.coef.abs().mean() + l.base.abs().mean() for l in m.layers)
        if method == "bimt":
            loss = loss + lam_w * m.wire_cost(xtr[:512]) + 1e-2 * m.repulsion()
        elif m.voting:
            loss = loss + 1e-2 * m.repulsion()
        m.zero_grad(); loss.backward(); return loss
    opt = torch.optim.LBFGS(m.parameters(), lr=1, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
    good = {k: v.clone() for k, v in m.state_dict().items()}
    for st in range(200):
        opt.step(lambda: closure(st))
        if not all(torch.isfinite(p).all() for p in m.parameters()):
            m.load_state_dict(good)
            opt = torch.optim.LBFGS(m.parameters(), lr=0.5, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
            continue
        good = {k: v.clone() for k, v in m.state_dict().items()}
        if m.voting and st % 5 == 0:
            m.accumulate(xtr[:512])
        if SQUASH == "range" and st % 5 == 0 and st < 80:
            m.update_ranges(xtr[:512], rate=0.5)
    if m.voting:
        anneal(m, 1.0)
    m.prune(xtr)
    opt2 = torch.optim.LBFGS([p for l in m.layers for p in l.parameters()] + [m.bias], lr=1, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
    def rf():
        loss = ((m(xtr) - ytr) ** 2).mean(); opt2.zero_grad(); loss.backward(); return loss
    for _ in range(100):
        opt2.step(rf)
    with torch.no_grad():
        xva, yva = data(task, 2000, s_va)           # validation set (for choosing lambda), disjoint from test
        val = relerr(m, xva, yva)
    rmse = relerr(m, xte, yte)
    each = {"rel. RMSE per output": relerr_each(m, xte, yte)} if yte.shape[1] > 1 else {}
    if os.environ.get("MODEL_OUT"):                 # after evaluation; reads the model only
        torch.save({"model": m, "state_dict": m.state_dict(), "task": task, "seed": seed, "widths": widths, "method": method,
                    "lamf": os.environ.get("LAMF")}, os.environ["MODEL_OUT"])
    if os.environ.get("EDGES_OUT"):
        import numpy as np
        with torch.no_grad():
            out, h = {}, xtr[:256]                    # 256 training points keep the files small
            for l, layer in enumerate(m.layers):
                e = layer.edges(h); gv = m.votes(l) * getattr(m, f"mask{l}"); Y = e * gv[None]
                out[f"U{l}"], out[f"Y{l}"], out[f"M{l}"] = h.numpy(), Y.numpy(), (getattr(m, f"mask{l}") > 0).numpy()
                h = Y.sum(-1)
            out["bias"] = m.bias.detach().numpy(); out["pred"] = m(xtr[:256]).numpy()
        np.savez_compressed(os.environ["EDGES_OUT"], **out)
    return rmse, {"val RMSE": round(val, 4), **each, **structure([getattr(m, f"mask{l}") for l in range(len(widths) - 1)], thr=0.5)}


if __name__ == "__main__":
    method = sys.argv[1]
    tasks = sys.argv[2:] or list(TASKS)
    out = {}
    for task in tasks:
        n_out = data(task, 4, 0)[1].shape[1]
        widths = [TASKS[task][0], WIDE, max(3, WIDE // 2), n_out] if task in ("two_sums", "bimt_comp") or task.startswith(("F_", "X_")) else [TASKS[task][0], WIDE, n_out]
        runs = []
        for seed in ([int(s) for s in os.environ["SEEDLIST"].split(",")] if os.environ.get("SEEDLIST") else range(int(os.environ.get("SEEDS", 5)))):
            t = time.time(); rmse, st = run(method, task, widths, seed)
            r = {"rel. RMSE": round(rmse, 4), **st, "sec": round(time.time() - t)}
            runs.append(r); print(task, method, seed, r, flush=True)
        out[task] = runs
        json.dump(out, open(os.environ.get("JSON_OUT", f"tvs_base_{method}_{SQUASH}.json"), "w"), ensure_ascii=False, indent=1)
