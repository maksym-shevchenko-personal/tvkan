"""Structure discovery: TVS-KAN (variant A) vs pykan (L1 + entropy, then prune) on functions with known graphs.
python tvs_run.py [task ...] """
import json, math, sys, time
import numpy as np
import torch
from tvs_kan import TVSKAN

torch.set_num_threads(int(__import__("os").environ.get("THREADS", 2)))

TASKS = {
    # name: (n_in, function, true active inputs, true minimal widths, note)
    "exp_sin": (2, lambda x: torch.exp(torch.sin(math.pi * x[:, 0]) + x[:, 1] ** 2), [0, 1], [2, 1, 1]),
    "two_sums": (4, lambda x: torch.exp(0.5 * (torch.sin(math.pi * (x[:, 0] ** 2 + x[:, 1] ** 2)) + torch.sin(math.pi * (x[:, 2] ** 2 + x[:, 3] ** 2)))), [0, 1, 2, 3], [4, 2, 1, 1]),
    "distractors": (6, lambda x: torch.sin(math.pi * x[:, 0]) * 0 + x[:, 0] * x[:, 1] + torch.cos(math.pi * x[:, 2]), [0, 1, 2], [3, 2, 1]),
    # harder: 10 inputs, 4 relevant; separable sum of a product and two univariate terms
    "sparse10": (10, lambda x: torch.sin(math.pi * x[:, 0]) * x[:, 1] + x[:, 2] ** 2 - torch.exp(x[:, 3]), [0, 1, 2, 3], [4, 3, 1]),
    # harder: nested composition, Feynman-like Gaussian times oscillation, 3 inputs + 2 distractors
    # BIMT symbolic tasks (Liu, PhD thesis 2025, ch. 4, pp. 139-140); multi-output; truth = inputs per output
    "bimt_indep": (4, lambda x: torch.stack([x[:, 1] ** 2 + torch.sin(math.pi * x[:, 3]), (x[:, 0] + x[:, 2]) ** 3], 1),
                   [[1, 3], [0, 2]], [4, 2, 2]),
    "bimt_share": (3, lambda x: torch.stack([x[:, 0] ** 2, x[:, 0] ** 2 + x[:, 1] ** 2, x[:, 0] ** 2 + x[:, 1] ** 2 + x[:, 2] ** 2], 1),
                   [[0], [0, 1], [0, 1, 2]], [3, 3, 3]),
    "bimt_comp": (4, lambda x: torch.sqrt((x[:, 0] - x[:, 1]) ** 2 + (x[:, 2] - x[:, 3]) ** 2), [[0, 1, 2, 3]], [4, 2, 1, 1]),
    "gauss_cos": (5, lambda x: torch.exp(-(x[:, 0] ** 2 + x[:, 1] ** 2)) * torch.cos(math.pi * x[:, 2]), [0, 1, 2], [3, 2, 1]),
}


from feyn_tasks import tasks as _feyn
TASKS.update(_feyn())
from new_tasks import tasks as _new        # synthetic structure tasks X_* (added after the freeze; harness only)
TASKS.update(_new())


def data(task, n, seed):
    n_in, f = TASKS[task][0], TASKS[task][1]
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, n_in, generator=g) * 2 - 1
    if len(TASKS[task]) > 4:                       # explicit input ranges (Feynman held-out set)
        lo = torch.tensor([r[0] for r in TASKS[task][4]], dtype=x.dtype); hi = torch.tensor([r[1] for r in TASKS[task][4]], dtype=x.dtype)
        xr = lo + (x + 1) / 2 * (hi - lo)
        y = TASKS[task][1](xr)                      # target from physical inputs; the networks see x in [-1, 1]
        return x, (y[:, None] if y.dim() == 1 else y)
    y = f(x)
    return x, (y[:, None] if y.dim() == 1 else y)


import os as _os
# voting schedule knobs (exploratory screening after v3; the defaults are v3's schedule, unchanged)
_SIG_END = float(_os.environ.get("TV_SIGMA_END", 1.0)); _MMAX = float(_os.environ.get("TV_MMAX", 3.0)); _QMAX = float(_os.environ.get("TV_QMAX", 4.0))


def anneal(m, frac):
    m.sigma = 3.0 * (_SIG_END / 3.0) ** frac       # 3.0 -> 1.0 (layers are 1 apart)
    m.m = _MMAX * min(1.0, frac / 0.6)             # stick sharpness 0 -> 3
    m.q = _QMAX * min(1.0, max(0.0, (frac - 0.2) / 0.6))   # non-maximum suppression switched on after 20%


def train_tvs(task, widths, seed, steps=4000, lam=1e-3):
    xtr, ytr = data(task, 2000, 1); xte, yte = data(task, 2000, 2)
    torch.manual_seed(seed)
    m = TVSKAN(widths, seed=seed)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for st in range(steps):
        anneal(m, st / steps)
        i = torch.randint(0, len(xtr), (256,))
        loss = ((m(xtr[i]) - ytr[i]) ** 2).mean()
        reg = sum(l.coef.abs().mean() + l.base.abs().mean() for l in m.layers)
        opt.zero_grad(); (loss + lam * reg + 1e-2 * m.repulsion()).backward(); opt.step()
        if st % 25 == 0:
            m.accumulate(xtr[:512])
    anneal(m, 1.0)
    with torch.no_grad():
        rmse = float(((m(xte) - yte) ** 2).mean().sqrt() / yte.std())
    sal = m.saliency(xtr)
    return m, rmse, sal


def train_pykan(task, widths, seed, steps=200):
    from kan import KAN
    xtr, ytr = data(task, 2000, 1); xte, yte = data(task, 2000, 2)
    ds = {"train_input": xtr, "train_label": ytr, "test_input": xte, "test_label": yte}
    m = KAN(width=widths, grid=5, k=3, seed=seed, auto_save=False)
    m.fit(ds, opt="LBFGS", steps=steps, lamb=0.002, lamb_entropy=2.0, log=10 ** 9)
    m.attribute()
    sal = [s.detach() / s.detach().max().clamp_min(1e-12) for s in m.edge_scores]
    with torch.no_grad():
        rmse = float(((m(xte) - yte) ** 2).mean().sqrt() / yte.std())
    return m, rmse, sal


def per_output_inputs(sal, thr=0.05):
    """For each output node: the inputs reachable from it through active edges."""
    act = [(s > thr).float() for s in sal]
    R = act[0]
    for a in act[1:]: R = (a @ R).clamp(max=1)
    return [[int(i) for i in torch.nonzero(R[o] > 0)[:, 0]] for o in range(R.shape[0])]


def structure(sal, thr=0.05):
    """Active edges per layer, active inputs (connected to an active path) and active nodes per layer."""
    act = [s > thr for s in sal]
    # keep only nodes on an input->output path
    n_layers = len(act)
    fwd = [torch.ones(act[0].shape[1], dtype=torch.bool)]
    for l in range(n_layers):
        fwd.append((act[l] & fwd[l][None, :]).any(1))
    bwd = [None] * (n_layers + 1); bwd[-1] = torch.ones(act[-1].shape[0], dtype=torch.bool)
    for l in range(n_layers - 1, -1, -1):
        bwd[l] = (act[l] & bwd[l + 1][:, None]).any(0)
    alive = [f & b for f, b in zip(fwd, bwd)]
    edges = sum(int((act[l] & alive[l + 1][:, None] & alive[l][None, :]).sum()) for l in range(n_layers))
    return {"per-output inputs": per_output_inputs(sal, thr), "active edges": edges, "active inputs": [int(i) for i in torch.nonzero(alive[0])[:, 0]],
            "active nodes per layer": [int(a.sum()) for a in alive]}


if __name__ == "__main__":
    tasks = sys.argv[1:] or list(TASKS)
    out = {}
    for task in tasks:
        n_in = TASKS[task][0]
        widths = [n_in, 5, 3, 1] if task == "two_sums" else [n_in, 5, 1]
        for name, fn in [("TVS-KAN", train_tvs), ("pykan", train_pykan)]:
            runs = []
            for seed in range(3):
                t = time.time()
                m, rmse, sal = fn(task, widths, seed)
                st = structure(sal)
                r = {"rel. RMSE": round(rmse, 4), **st, "sec": round(time.time() - t)}
                runs.append(r); print(task, name, seed, r, flush=True)
                if seed == 0 and name == "TVS-KAN":
                    torch.save(m.state_dict(), f"tvs_{task}.pt")
            out[f"{task} / {name}"] = runs
        out[f"{task} / truth"] = {"active inputs": TASKS[task][2], "minimal widths": TASKS[task][3]}
    json.dump(out, open("tvs_results_" + "_".join(tasks) + ".json", "w"), ensure_ascii=False, indent=1)
