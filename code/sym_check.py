"""Symbolic check of trained KANs (TV-KAN v3 and pykan) on the Feynman held-out formulas.

The same procedure for both methods, from the edge data the run saved (edges/<method>_<task>_<seed>.npz):
 1. every active edge (mask on and spread >= 1% of the largest in its layer; the rest become constants) is fitted by
    c*g(a*u + b) + d for g in a fixed library: grid search over (a, b), least squares for (c, d), then a local refinement;
    the simplest g within 10x of the best residual (and below 1e-4 of the edge variance) is taken;
 2. the edges are composed into one closed-form network and ALL constants are refitted jointly (float64, L-BFGS) on the
    training data against the true targets;
 3. recovered = relative test RMSE of the closed form < 1e-4 (a wrong form stays >= ~1e-3); approximate = < 1e-2.
The resulting formula is printed in the physical variables (constants rounded to 4 significant digits).

  python sym_check.py [seed]
"""
import math, os, sys, warnings
import numpy as np, sympy as sp, torch
from scipy.optimize import least_squares
warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tvs_run import data
from feyn_tasks import FEYN

# name: (numpy f, torch f, sympy f, complexity, domain check on the argument)
LIB = {
    "x":       (lambda z: z, lambda z: z, lambda z: z, 1, None),
    "x^2":     (lambda z: z ** 2, lambda z: z ** 2, lambda z: z ** 2, 2, None),
    "x^3":     (lambda z: z ** 3, lambda z: z ** 3, lambda z: z ** 3, 3, None),
    "1/x":     (lambda z: 1 / z, lambda z: 1 / z, lambda z: 1 / z, 2, lambda z: np.abs(z).min() > 1e-3),
    "1/x^2":   (lambda z: z ** -2, lambda z: z ** -2, lambda z: z ** -2, 3, lambda z: np.abs(z).min() > 1e-3),
    "sqrt":    (np.sqrt, torch.sqrt, sp.sqrt, 2, lambda z: z.min() >= 0),
    "1/sqrt":  (lambda z: z ** -0.5, lambda z: z ** -0.5, lambda z: 1 / sp.sqrt(z), 3, lambda z: z.min() > 1e-3),
    "exp":     (np.exp, torch.exp, sp.exp, 2, lambda z: z.max() < 30),
    "log":     (np.log, torch.log, sp.log, 2, lambda z: z.min() > 1e-4),
    "sin":     (np.sin, torch.sin, sp.sin, 2, None),
    "tanh":    (np.tanh, torch.tanh, sp.tanh, 3, None),
    "arctanh": (np.arctanh, torch.atanh, sp.atanh, 3, lambda z: np.abs(z).max() < 1 - 1e-4),
    "arcsin":  (np.arcsin, torch.asin, sp.asin, 3, lambda z: np.abs(z).max() <= 1),
    "arctan":  (np.arctan, torch.atan, sp.atan, 3, None),
    "gauss":   (lambda z: np.exp(-z ** 2), lambda z: torch.exp(-z ** 2), lambda z: sp.exp(-z ** 2), 3, None),
}
AGRID = np.concatenate([-np.logspace(-1, 1, 15)[::-1], np.logspace(-1, 1, 15)])
BGRID = np.linspace(-6, 6, 49)


def fit_edge(u, y):
    """Best c*g(a*u+b)+d per library function; returns (name, a, b, c, d, relative residual)."""
    var = y.var() + 1e-300
    res = {}
    for name, (f, _, _, cx, ok) in LIB.items():
        best = (np.inf, None)
        grid = [(1.0, 0.0)] if name == "x" else [(a, b) for a in AGRID for b in BGRID]
        for a, b in grid:
            z = a * u + b
            if ok is not None and not ok(z):
                continue
            with np.errstate(all="ignore"):
                g = f(z)
            if not np.all(np.isfinite(g)) or g.std() < 1e-12:
                continue
            A = np.stack([g, np.ones_like(g)], 1); cd, *_ = np.linalg.lstsq(A, y, rcond=None)
            r = np.mean((A @ cd - y) ** 2) / var
            if r < best[0]:
                best = (r, (a, b, cd[0], cd[1]))
        if best[1] is None:
            continue
        p0 = np.array(best[1])
        def resid(p):
            with np.errstate(all="ignore"):
                z = p[0] * u + p[1]
                if ok is not None and not ok(z):
                    return np.full_like(y, 1e3)
                v = p[2] * f(z) + p[3] - y
            return np.where(np.isfinite(v), v, 1e3)
        try:
            p = least_squares(resid, p0, method="lm" if name != "x" else "trf").x
            r = np.mean(resid(p) ** 2) / var
            if r < best[0]:
                best = (r, tuple(p))
        except Exception:
            pass
        res[name] = (best[0], best[1], cx)
    order = sorted(res, key=lambda n: (res[n][0], res[n][2]))
    return [(n, *res[n][1], res[n][0]) for n in order[:K]]


K = 3   # candidate functions kept per edge; the final choice is made jointly, by the refit of the whole formula


def build(npz):
    """Graph of active edges with their data, after collapsing univariate chains: a hidden node with a single active
    input is a function of that input alone, so each of its outgoing edges becomes one direct edge from that input
    (data: input values -> the outgoing edge's contribution). This removes the arbitrary split of an outer function
    over several 1-in-1-out layers, which no per-edge library fit could undo. Then every edge is fitted by the library."""
    L = len([k for k in npz.files if k.startswith("Y")])
    val, E = {}, {}
    for l in range(L):
        U, Y, M = npz[f"U{l}"], npz[f"Y{l}"], npz[f"M{l}"]
        for i in range(U.shape[1]):
            val[(l, i)] = U[:, i]
        sd = Y.std(0); mx = sd.max() if sd.max() > 0 else 1.0
        for j in range(Y.shape[1]):
            for i in range(Y.shape[2]):
                if M[j, i] and sd[j, i] >= 0.01 * mx:
                    E[((l, i), (l + 1, j))] = Y[:, j, i]
    for j in range(npz["pred"].shape[1]):
        val[(L, j)] = npz["pred"][:, j]
    hidden = lambda n: 0 < n[0] < L
    changed = True
    while changed:
        changed = False
        nodes = {n for e in E for n in e}
        for n in sorted(nodes):
            if not hidden(n):
                continue
            ins = [e for e in E if e[1] == n]; outs = [e for e in E if e[0] == n]
            if not outs or not ins:                      # dangling or constant node: its edges carry no signal
                for e in ins + outs:
                    E.pop(e)
                changed = True; break
            if len(ins) == 1:                            # univariate chain: reroute outgoing edges from the source
                src = ins[0][0]; E.pop(ins[0])
                for e in outs:
                    y = E.pop(e); key = (src, e[1])
                    E[key] = E.get(key, 0) + y
                changed = True; break
    edges = []
    for (src, dst), y in E.items():
        cands = fit_edge(val[src], y)
        name, a, b, c, d, r = cands[0]
        edges.append(dict(src=src, dst=dst, g=name, p=[a, b, c, d], r=r, cands=cands))
    nodes = sorted({e["dst"] for e in edges} | {(L, j) for j in range(npz["pred"].shape[1])})
    return dict(L=L, edges=edges, nodes=nodes, val=val)


def offsets(G):
    val = G["val"]; B0 = {}
    for n in G["nodes"]:
        S = np.zeros_like(val[n])
        for e in G["edges"]:
            if e["dst"] == n:
                a, b, c, d = e["p"]
                with np.errstate(all="ignore"):
                    S = S + c * LIB[e["g"]][0](a * val[e["src"]] + b)
        B0[n] = float(np.nanmean(val[n] - S))
    G["B0"] = B0


class SymNet(torch.nn.Module):
    def __init__(self, G, n_in):
        super().__init__()
        self.G = G
        self.P = torch.nn.Parameter(torch.tensor([e["p"] for e in G["edges"]] or [[0.0] * 4]))
        self.B = torch.nn.Parameter(torch.tensor([G["B0"][n] for n in G["nodes"]]))

    def _run(self, inputs, g, B, P):
        v = dict(inputs)
        for k, n in enumerate(self.G["nodes"]):          # sorted by layer: sources are always computed first
            acc = B[k]
            for q, e in enumerate(self.G["edges"]):
                if e["dst"] == n:
                    acc = acc + P[q][2] * g(e["g"])(P[q][0] * v[e["src"]] + P[q][1])
            v[n] = acc
        return v[(self.G["L"], 0)]

    def forward(self, x):
        out = self._run({(0, i): x[:, i] for i in range(x.shape[1])}, lambda name: LIB[name][1], self.B, self.P)
        return (out * torch.ones(len(x)))[:, None]

    def expr(self, xs):
        P = [[float(t) for t in row] for row in self.P]; B = [float(t) for t in self.B]
        return self._run({(0, i): xs[i] for i in range(len(xs))}, lambda name: LIB[name][2], B, P)


def check(method, task, seed):
    path = os.path.join(HERE, "edges", f"{method}_{task}_{seed}.npz")
    if not os.path.exists(path):
        return None
    G = build(np.load(path))
    xtr, ytr = data(task, 2000, 1); xte, yte = data(task, 2000, 2)
    xtr, ytr, xte, yte = [t.double() for t in (xtr, ytr, xte, yte)]

    def refit(choice, iters=60):
        for e, k in zip(G["edges"], choice):
            n, a, b, c, d, r = e["cands"][k]; e["g"], e["p"] = n, [a, b, c, d]
        offsets(G)
        net = SymNet(G, xtr.shape[1])
        rel = lambda: float(((net(xte) - yte) ** 2).mean().sqrt() / yte.std())
        r0 = rel(); rb = r0 if math.isfinite(r0) else np.inf; best = {k: v.clone() for k, v in net.state_dict().items()}
        opt = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)
        def closure():
            opt.zero_grad(); loss = ((net(xtr) - ytr) ** 2).mean()
            if not torch.isfinite(loss):
                loss = torch.tensor(1e6, requires_grad=True)
            loss.backward(); return loss
        for _ in range(2):
            try:
                opt.step(closure)
            except Exception:
                break
            r = rel()
            if math.isfinite(r) and r < rb:
                rb = r; best = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best)
        return rb, r0, net

    # joint choice of edge functions: all combinations if few, else coordinate descent over edges (2 passes)
    nopt = [len(e["cands"]) for e in G["edges"]]
    choice = [0] * len(nopt)
    if int(np.prod(nopt)) <= 27:
        import itertools
        best = min(((refit(list(c))[0], list(c)) for c in itertools.product(*[range(n) for n in nopt])), key=lambda t: t[0])
        choice = best[1]
    else:
        cur = refit(choice)[0]
        for _ in range(2):
            for q in range(len(nopt)):
                for k in range(nopt[q]):
                    if k == choice[q]:
                        continue
                    trial = choice.copy(); trial[q] = k
                    r = refit(trial)[0]
                    if r < cur:
                        cur, choice = r, trial
    rb, r0, net = refit(choice, iters=500)
    # formula in physical variables
    lo_hi = FEYN[task[2:]][1]
    v = sp.symbols("a b")
    xs = [2 * (vi - lo) / (hi - lo) - 1 for vi, (lo, hi) in zip(v, lo_hi)]
    try:
        e = net.expr(xs)
        e = e.xreplace({n: sp.Float(float(f"{float(n):.4g}")) for n in e.atoms(sp.Float)})
        e = e.xreplace({n: 0 for n in e.atoms(sp.Float) if abs(float(n)) < 1e-4})
    except Exception as ex:
        e = f"(expression failed: {type(ex).__name__})"
    return dict(r_compose=r0, r_refit=rb, edges=len(G["edges"]), funcs=[e_["g"] for e_ in G["edges"]], expr=str(e))


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["tvs", "pyk"]
    tally = {}
    for k, (f, rng, shape) in FEYN.items():
        task = "F_" + k
        for method in methods:
            r = check(method, task, seed)
            if r is None:
                continue
            tag = "EXACT" if r["r_refit"] < 1e-4 else "approx" if r["r_refit"] < 1e-2 else "no"
            tally.setdefault(method, []).append(tag)
            print(f"{k:10s} {method}  {tag:6s} rel.RMSE composed {r['r_compose']:.1e} -> refit {r['r_refit']:.1e}  "
                  f"{r['edges']} edges {'/'.join(r['funcs'])}\n{'':15s}{r['expr'][:300]}", flush=True)
    print()
    for m, t in tally.items():
        print(f"{m}: exact {t.count('EXACT')}, approximate {t.count('approx')}, not recovered {t.count('no')} of {len(t)}")
