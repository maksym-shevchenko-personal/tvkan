"""Structure metrics for the synthetic X_* tasks, computed from a saved final model (harness only; reads models).

Thresholds fixed before any X_* run (plan of 2026-12-11):
  input active      RMS over points of the central difference d f / d x_i (delta 0.05) >= 0.005 * std of that output
  modules           spurious cross-group coupling: RMS mixed difference over the 9 cross pairs / over the 6 within-group
                    pairs >= 0.05
  link (c x3 x4)    found: pair (x3, x4) is the strongest cross pair and RMS(D34) / c in [0.5, 1.5]; the other 8 cross
                    pairs stay below 0.05 of the within-group RMS
  shared            node serves all three outputs: replacing it by its mean raises each output's relative RMSE by
                    >= 0.05 / 0.1 / 0.2; h in one node: max |corr(node, h)| >= 0.95; h in the first hidden layer:
                    multiple correlation of h on that layer >= 0.99
  ring              number of the 8 true pairs among the 8 strongest of the 28 pairs
  weak              Delta(x) = f(x9 = 0.9) - f(x9 = -0.9); eps_hat = slope of Delta on x2 / 5.4; found: x9 active and
                    eps_hat in [0.5 eps, 1.5 eps]; at eps = 0 a false find is x9 active
Mixed differences: D_ij = [f(+i+j) - f(+i-j) - f(-i+j) + f(-i-j)] / (4 delta^2), delta = 0.05, 2000 points in
[-0.95, 0.95]^n (fixed generator).

python struct_metrics.py <out.json> <model.pt> <task> <seed>"""
import itertools
import json
import os
import sys

import numpy as np
import torch

DELTA = 0.05
NPTS = 2000


class Net:
    """Uniform view of a saved model: forward and per-layer node values, with optional replacement of one hidden node
    (layer l, index j) by a constant."""

    def __init__(self, ck):
        self.kind = ck.get("kind") or ("pyk" if "model" not in ck else "tvs")
        if "model" in ck:
            self.m, self.kind = ck["model"], "tvs"
        else:
            from kan import KAN
            self.m = KAN(width=ck["width"], grid=ck.get("grid", 5), k=ck.get("k", 3), auto_save=False, seed=0)
            self.m.load_state_dict(ck["state_dict"])
            self.kind = "pyk"
        self.m.eval()

    @torch.no_grad()
    def layers(self, x, fix=None):
        """Node values per layer: [x, h1, ..., out]. fix = (l, j, value) replaces node j of layer l (1 <= l < L)."""
        hs = [x]; h = x; m = self.m
        if self.kind == "tvs":
            for l, layer in enumerate(m.layers):
                e = layer.edges(h); gv = m.votes(l) * getattr(m, f"mask{l}")
                h = (e * gv[None]).sum(-1)
                if l == len(m.layers) - 1:
                    h = h + m.bias
                elif fix is not None and fix[0] == l + 1:
                    h = h.clone(); h[:, fix[1]] = fix[2]
                hs.append(h)
        else:
            for l in range(m.depth):
                y, _, _, _ = m.act_fun[l](h)
                h = m.node_scale[l][None] * (m.subnode_scale[l][None] * y + m.subnode_bias[l][None]) + m.node_bias[l][None]
                if l < m.depth - 1 and fix is not None and fix[0] == l + 1:
                    h = h.clone(); h[:, fix[1]] = fix[2]
                hs.append(h)
        return hs

    @torch.no_grad()
    def __call__(self, x):
        return self.m(x)

    def hidden_alive(self, x):
        """(layer, node) pairs of hidden nodes whose value varies on x."""
        hs = self.layers(x)
        return [(l, j) for l in range(1, len(hs) - 1) for j in range(hs[l].shape[1]) if float(hs[l][:, j].std()) > 1e-8]


def points(n_in, lo=-0.95, hi=0.95, n=NPTS, seed=4242):
    g = torch.Generator().manual_seed(seed)
    return lo + (hi - lo) * torch.rand(n, n_in, generator=g)


@torch.no_grad()
def partial_rms(f, x):
    """RMS over x of the central difference d f_k / d x_i: array (n_out, n_in)."""
    out = []
    for i in range(x.shape[1]):
        e = torch.zeros(x.shape[1]); e[i] = DELTA
        d = (f(x + e) - f(x - e)) / (2 * DELTA)
        out.append(d.pow(2).mean(0).sqrt())
    return torch.stack(out, 1).numpy()


@torch.no_grad()
def mixed_rms(f, x, k=0):
    """RMS over x of the mixed difference for every pair (i, j), output k: dict (i, j) -> value."""
    n = x.shape[1]; res = {}
    for i, j in itertools.combinations(range(n), 2):
        ei = torch.zeros(n); ei[i] = DELTA; ej = torch.zeros(n); ej[j] = DELTA
        d = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej))[:, k] / (4 * DELTA ** 2)
        res[(i, j)] = float(d.pow(2).mean().sqrt())
    return res


def as2d(f):
    return lambda x: (lambda y: y[:, None] if y.dim() == 1 else y)(f(x))


def active_inputs(f, x, thr=0.005):
    """Per output: inputs with RMS partial difference >= thr * std of that output; and the union."""
    P = partial_rms(f, x)
    sd = f(x).std(0).numpy()
    per = [[int(i) for i in np.nonzero(P[k] >= thr * max(sd[k], 1e-12))[0]] for k in range(P.shape[0])]
    return per, sorted(set(i for p in per for i in p))


def modules_metrics(f, x, c=None):
    D = mixed_rms(f, x)
    g1, g2 = [0, 1, 2], [3, 4, 5]
    within = [D[p] for p in D if (p[0] in g1 and p[1] in g1) or (p[0] in g2 and p[1] in g2)]
    cross = {p: D[p] for p in D if (p[0] in g1 and p[1] in g2)}
    w = float(np.sqrt(np.mean(np.square(within))))
    out = {"within RMS": round(w, 5)}
    if c is None:
        r = float(np.sqrt(np.mean(np.square(list(cross.values()))))) / max(w, 1e-12)
        out.update({"cross/within": round(r, 5), "spurious cross coupling": r >= 0.05})
    else:
        top = max(cross, key=cross.get)
        others = [v for p, v in cross.items() if p != (2, 3)]
        r_others = float(np.sqrt(np.mean(np.square(others)))) / max(w, 1e-12)
        ratio = cross[(2, 3)] / c
        out.update({"link strength / c": round(ratio, 4), "link strongest cross pair": top == (2, 3),
                    "other cross/within": round(r_others, 5),
                    "link found": bool(top == (2, 3) and 0.5 <= ratio <= 1.5 and r_others < 0.05)})
    return out


def ring_metrics(f, x):
    D = mixed_rms(f, x)
    true = {(i, (i + 1) % 8) if i < (i + 1) % 8 else ((i + 1) % 8, i) for i in range(8)}
    top8 = sorted(D, key=D.get, reverse=True)[:8]
    return {"true pairs in top 8": len(true & set(top8)), "pair strengths": {f"{i},{j}": round(v, 4) for (i, j), v in D.items()}}


def weak_metrics(f, x, eps, active):
    xp, xm = x.clone(), x.clone(); xp[:, 8] = 0.9; xm[:, 8] = -0.9
    with torch.no_grad():
        d = (f(xp) - f(xm))[:, 0].numpy()
    x2 = x[:, 1].numpy()
    slope = float(np.polyfit(x2, d, 1)[0])
    eh = slope / 5.4
    a9 = 8 in active
    out = {"eps": eps, "eps_hat": round(eh, 6), "x9 active": a9}
    if eps > 0:
        out["found"] = bool(a9 and 0.5 * eps <= eh <= 1.5 * eps)
    else:
        out["false find"] = bool(a9)
    return out


def shared_metrics(net, task, seed, xte, yte):
    from new_tasks import h_shared
    base = ((net(xte) - yte) ** 2).mean(0).sqrt() / yte.std(0)
    alive = net.hidden_alive(xte)
    hs = net.layers(xte)
    counts = {0.05: 0, 0.1: 0, 0.2: 0}
    for l, j in alive:
        val = float(hs[l][:, j].mean())
        out = net.layers(xte, fix=(l, j, val))[-1]
        inc = (((out - yte) ** 2).mean(0).sqrt() / yte.std(0) - base).numpy()
        for t in counts:
            counts[t] += bool((inc >= t).all())
    h = h_shared(xte).numpy()
    cors = [abs(np.corrcoef(hs[l][:, j].numpy(), h)[0, 1]) for l, j in alive]
    L1 = [j for l, j in alive if l == 1]
    if L1:
        A = np.c_[np.ones(len(h)), hs[1][:, L1].numpy()]
        coef, *_ = np.linalg.lstsq(A, h, rcond=None)
        R = float(np.corrcoef(A @ coef, h)[0, 1])
    else:
        R = 0.0
    mc = float(max(cors)) if cors else 0.0
    return {"rel RMSE per output": [round(float(v), 4) for v in base],
            "nodes serving all outputs": {str(t): v for t, v in counts.items()},
            "max |corr(node, h)|": round(mc, 4), "h in one node": mc >= 0.95,
            "layer-1 multiple corr with h": round(R, 4), "h in layer 1": R >= 0.99}


def metrics(f, task, n_in, xte=None, yte=None, net=None, seed=0):
    x = points(n_in)
    per, act = active_inputs(as2d(f), x)
    out = {"active inputs": act, "active inputs per output": per}
    F = as2d(f)
    if task == "X_modules":
        out.update(modules_metrics(F, x))
    elif task.startswith("X_link_c"):
        out.update(modules_metrics(F, x, c=float(task.split("_c")[1])))
    elif task == "X_ring":
        out.update(ring_metrics(F, x))
    elif task.startswith("X_weak_e"):
        out.update(weak_metrics(F, x, float(task.split("_e")[1]), act))
    elif task == "X_shared":
        out["branches pure"] = bool(per[0] and 3 in per[0] and 4 not in per[0] and 5 not in per[0] and
                                    4 in per[1] and 3 not in per[1] and 5 not in per[1] and
                                    5 in per[2] and 3 not in per[2] and 4 not in per[2])
        if net is not None:
            out.update(shared_metrics(net, task, seed, xte, yte))
    return out


def main():
    out_path, model_path, task, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tvs_run import TASKS, data
    from tvs_run2 import dseeds
    ck = torch.load(model_path, weights_only=False)
    net = Net(ck)
    n_in = TASKS[task][0]
    _, s_te, _, _ = dseeds(task, seed)
    xte, yte = data(task, 2000, s_te)
    with torch.no_grad():
        pred = net(xte); lay = net.layers(xte)[-1]
    res = {"task": task, "seed": seed, "layers/forward max diff": float((pred - lay).abs().max()),
           **metrics(net, task, n_in, xte, yte, net, seed)}
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
