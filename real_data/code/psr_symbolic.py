"""Symbolic stage on the stage-1 networks: every edge that survives pruning is a 1-D function; match it against a
library of elementary functions of the PHYSICAL input (not the standardised one), pykan-style (y ~ c*f(x)+d).
python psr_symbolic.py TABLE OUT.json METHOD(tvs|pyk) SEED0 NSEEDS [PBSCALE=log|lin]"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psr_stage1 as S

PBSCALE = os.environ.get("PBSCALE", "log")
LIB = {   # name: (f, complexity)
    "x": (lambda x: x, 1), "x^2": (lambda x: x ** 2, 2), "x^3": (lambda x: x ** 3, 3),
    "sqrt|x|": (lambda x: np.sqrt(np.abs(x)), 2), "exp": (np.exp, 2), "exp(-x)": (lambda x: np.exp(-x), 2),
    "log|x|": (lambda x: np.log(np.abs(x) + 1e-12), 2), "1/x": (lambda x: 1 / (x + 1e-12 * np.sign(x + 1e-30)), 2),
    "log(1-x^2)": (lambda x: np.log(np.clip(1 - x ** 2, 1e-9, None)), 3), "1/(1-x^2)": (lambda x: 1 / np.clip(1 - x ** 2, 1e-9, None), 3),
    "sin": (np.sin, 2), "tanh": (np.tanh, 3), "|x|": (np.abs, 2),
}


def match(x, y):
    """Best library function for the curve y(x): least squares y = c f(x) + d; rank by R^2, tie-break by complexity."""
    res = []
    for name, (f, cx) in LIB.items():
        fx = f(x)
        if not np.all(np.isfinite(fx)) or np.std(fx) < 1e-12: continue
        A = np.stack([fx, np.ones_like(fx)], 1); coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - np.sum((A @ coef - y) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-30)
        res.append((name, float(r2), cx, float(coef[0]), float(coef[1])))
    res.sort(key=lambda t: (-round(t[1], 4), t[2]))
    lin = [r for r in res if r[0] == "x"]
    return res[:3] + ([("linear R2", lin[0][1])] if lin else [])


def edge_curves(model_kind, m, sc, X, l):
    """Sample each active edge of layer l over the range of its input; return {(j,i): (x_phys or hidden, phi)}."""
    out = {}
    with torch.no_grad():
        z = sc.x(X)
        if model_kind == "tvs":
            h = z
            for ll in range(l): h = (m.layers[ll].edges(h) * (m.votes(ll) * getattr(m, f"mask{ll}"))[None]).sum(-1)
            gv = m.votes(l) * getattr(m, f"mask{l}")
            lo, hi = h.min(0).values, h.max(0).values
            for i in range(h.shape[1]):
                grid = torch.zeros(200, h.shape[1]); grid[:, i] = torch.linspace(float(lo[i]), float(hi[i]), 200)
                e = m.layers[l].edges(grid) * gv[None]
                for j in range(e.shape[1]):
                    if gv[j, i] > 0: out[(j, i)] = (grid[:, i].numpy(), e[:, j, i].numpy())
        else:
            m(z)
            for i in range(m.width_in[l]):
                xs = m.acts[l][:, i]; order = torch.argsort(xs)
                for j in range(m.width_out[l + 1]):
                    if m.act_fun[l].mask[i, j] > 0:
                        out[(j, i)] = (xs[order].numpy(), m.spline_postacts[l][:, j, i][order].numpy())
    return out


def run(method, seed, X, y, w, D, names):
    sc = S.Scaler(X, y); wt = torch.tensor(w, dtype=torch.float32)[:, None]
    widths = [X.shape[1], 2, 1]
    if method == "tvs":
        torch.manual_seed(seed); f, st = S.fit_tvs(sc.x(X), sc.y(y), wt, widths, seed, c=S.C / sc.sy)
        m = f.__closure__[0].cell_contents
    else:
        f, st = S.fit_pyk(sc.x(X), sc.y(y), wt, widths, seed, c=S.C / sc.sy)
        if st.get("prune failed"): return {"seed": seed, "failed": True}
        m = f.__closure__[0].cell_contents
    rec = {"seed": seed, "active inputs": [names[i] for i in st["active inputs"]], "nodes": st["active nodes per layer"], "edges": {}}
    for l in range(2):
        for (j, i), (xg, phi) in edge_curves(method, m, sc, X, l).items():
            if np.std(phi) < 1e-6 * max(1, np.abs(phi).max()): continue
            # layer 0: express the edge in the physical input variable
            xphys = xg * sc.sx[i] + sc.mx[i] if l == 0 else xg
            label = f"L{l}: {names[i] if l == 0 else f'h{i}'} -> {'h%d' % j if l == 0 else 'out'}"
            if l == 0 and names[i] == "log Pb" and PBSCALE == "lin": label += " (Pb linear)"
            rec["edges"][label] = match(xphys, phi)
    return rec


if __name__ == "__main__":
    table, outf, method, s0, ns = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    D, X, y, sig = S.load(table); w = 1 / sig ** 2; w = w / w.mean(); names = list(S.NAMES)
    if PBSCALE == "lin":
        X = X.copy(); X[:, 0] = 10 ** X[:, 0]; names[0] = "Pb [d]"
    out = [run(method, s, X, y, w, D, names) for s in range(s0, s0 + ns)]
    for r in out: print(json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(out, open(outf, "w"), ensure_ascii=False, indent=1)
