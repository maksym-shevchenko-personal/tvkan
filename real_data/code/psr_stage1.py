"""Stage 1: which observables control the periastron advance, and in what form? No masses, no relativistic formula.
Inputs: log10 Pb, e, log10 mass function (Kepler), log10 spin period, log10 DM (last two are physically irrelevant).
Target: log10 OMDOT [deg/yr], weighted by measurement error with a 0.1 dex floor (unknown total mass)."""
import json, os, sys
os.makedirs("model", exist_ok=True)
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tvs_kan import TVSKAN
from tvs_run import anneal, structure

torch.set_num_threads(int(os.environ.get("THREADS", 2)))
NAMES = ["log Pb", "e", "log f_mass", "log P_spin", "log DM"]


def load(csv):
    D = pd.read_csv(csv); D = D[D.flag.isna()].copy()
    D = D[D.psr != "J0737-3039B"]                                  # same system as J0737-3039A
    D = D[D.OMDOT / D.OMDOT_err >= 3].copy()                       # significance cut, independent of any theory
    X = np.stack([np.log10(D.PB), D.ECC, np.log10(D.massfn), np.log10(D.P0), np.log10(D.DM)], 1)
    y = np.log10(D.OMDOT.values)
    sig = np.sqrt((D.OMDOT_err.values / D.OMDOT.values / np.log(10)) ** 2 + 0.1 ** 2)
    return D, X, y, sig


class Scaler:
    def __init__(self, X, y):
        self.mx, self.sx = X.mean(0), X.std(0); self.my, self.sy = y.mean(), y.std()
    def x(self, X): return torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)
    def y(self, y): return torch.tensor((y - self.my) / self.sy, dtype=torch.float32)[:, None]
    def inv(self, t): return t.detach().numpy()[:, 0] * self.sy + self.my


def lbfgs(params, closure, steps, lr=1.0):
    opt = torch.optim.LBFGS(params, lr=lr, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
    for st in range(steps):
        opt.step(lambda: closure(st))


C = 0.15   # Cauchy width in dex; set to normalised units at fit time

def rho(r, c):
    return torch.log1p((r / c) ** 2)


LAM = float(os.environ.get("LAM", 1e-2)); GRID = int(os.environ.get("GRID", 5)); SQUASH = os.environ.get("SQUASH", "tanh")

def fit_tvs(xt, yt, wt, widths, seed, lam=None, c=1.0):
    lam = LAM if lam is None else lam
    torch.manual_seed(seed); m = TVSKAN(widths, grid=GRID, seed=seed, init="permuted", squash=SQUASH)
    if SQUASH == "range": m.update_ranges(xt)
    def closure(st):
        anneal(m, st / 200)
        loss = (wt * rho(m(xt) - yt, c)).mean() + lam * sum(l.coef.abs().mean() + l.base.abs().mean() for l in m.layers) + 1e-2 * m.repulsion()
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
        if st % 5 == 0:
            m.accumulate(xt)
            if SQUASH == "range" and st < 80: m.update_ranges(xt, rate=0.5)
    anneal(m, 1.0); m.prune(xt)
    def refit(st):
        loss = (wt * rho(m(xt) - yt, c)).mean(); m.zero_grad(); loss.backward(); return loss
    lbfgs([p for l in m.layers for p in l.parameters()] + [m.bias], refit, 100)
    st = structure([getattr(m, f"mask{l}") for l in range(len(widths) - 1)], thr=0.5)
    return (lambda x: m(x)), st


def fit_pyk(xt, yt, wt, widths, seed, c=1.0):
    from kan import KAN
    # pykan's fit has no sample weights: repeat rows in proportion to weight (rounded), the closest drop-in
    rep = torch.clamp(torch.round(wt[:, 0] / wt.min()), 1, 20).long()
    xr, yr = xt.repeat_interleave(rep, 0), yt.repeat_interleave(rep, 0)
    ds = {"train_input": xr, "train_label": yr, "test_input": xt, "test_label": yt}
    m = KAN(width=widths, grid=GRID, k=3, seed=seed, auto_save=False)
    lf = lambda p, t: rho(p - t, c).mean()
    m.fit(ds, opt="LBFGS", steps=200, lamb=float(os.environ.get("PLAM", 0.01)), lamb_entropy=2.0, log=10 ** 9, loss_fn=lf)
    try:
        m = m.prune(edge_th=0.05)
    except RuntimeError as e:                      # pykan cannot prune a layer whose edges all vanished
        print("pykan prune failed (all edges of a layer removed):", e, flush=True)
        nan = lambda x: torch.full((len(x), 1), float("nan"))
        return nan, {"active edges": 0, "active inputs": [], "active nodes per layer": [], "prune failed": True}
    try: m.fit(ds, opt="LBFGS", steps=100, log=10 ** 9, update_grid=False, loss_fn=lf)
    except Exception as e: print("pykan refit failed:", type(e).__name__, flush=True)
    m.attribute()
    sal = [s.detach() / s.detach().max().clamp_min(1e-12) for s in m.edge_scores]
    return (lambda x: m(x)), structure(sal, thr=0.01)


def ols(Xtr, ytr, wtr):
    """Parametric baseline with the form chosen by hand: log w = a log Pb + b log(1-e^2) + c log f + d."""
    A = np.stack([Xtr[:, 0], np.log10(1 - Xtr[:, 1] ** 2), Xtr[:, 2], np.ones(len(Xtr))], 1)
    coef = np.linalg.lstsq(A, ytr, rcond=None)[0]
    for _ in range(50):                                   # Cauchy IRLS, same robust loss as the networks
        r = A @ coef - ytr; W = np.sqrt(wtr / (1 + (r / C) ** 2))
        coef = np.linalg.lstsq(A * W[:, None], ytr * W, rcond=None)[0]
    pred = lambda X: np.stack([X[:, 0], np.log10(1 - X[:, 1] ** 2), X[:, 2], np.ones(len(X))], 1) @ coef
    return pred, coef


def partial(f, sc, X, j, grid):
    """Model output as one input varies over grid, others at the median."""
    Z = np.repeat(np.median(X, 0)[None], len(grid), 0); Z[:, j] = grid
    with torch.no_grad(): return sc.inv(f(sc.x(Z)))


if __name__ == "__main__":
    D, X, y, sig = load(sys.argv[1]); out = {}; print("systems:", len(y), flush=True)
    w = 1 / sig ** 2; w = w / w.mean()
    widths = [5, 2, 1]; SEEDS = int(os.environ.get("SEEDS", 10)); S0 = int(os.environ.get("SEED0", 0))
    rng = np.random.default_rng(0); folds = rng.permutation(len(y)) % 5
    # ---- 5-fold cross-validated weighted RMS (dex) and full-data structure
    METHODS = os.environ.get("METHODS", "tvs,pyk,ols").split(",")
    for name, fn in [(n, f) for n, f, k in [("TVS-KAN", fit_tvs, "tvs"), ("pykan", fit_pyk, "pyk"), ("OLS hand-chosen form", None, "ols")] if k in METHODS]:
        cv = []
        for s in (range(S0, S0 + SEEDS) if fn else [0]):
            res = np.zeros_like(y)
            for k in range(5):
                tr, te = folds != k, folds == k
                if fn is None:
                    pred, _ = ols(X[tr], y[tr], w[tr]); res[te] = pred(X[te]) - y[te]
                else:
                    sc = Scaler(X[tr], y[tr])
                    f, _ = fn(sc.x(X[tr]), sc.y(y[tr]), torch.tensor(w[tr], dtype=torch.float32)[:, None], widths, s, c=C / sc.sy)
                    with torch.no_grad(): res[te] = sc.inv(f(sc.x(X[te]))) - y[te]
            cv.append(float(np.median(np.abs(res))))
        full = []
        if fn is not None:
            sc = Scaler(X, y)
            for s in range(S0, S0 + SEEDS):
                f, st = fn(sc.x(X), sc.y(y), torch.tensor(w, dtype=torch.float32)[:, None], widths, s, c=C / sc.sy)
                with torch.no_grad(): rr = sc.inv(f(sc.x(X))) - y
                rejected = [D.psr.values[i] for i in np.where(np.abs(rr) > 0.5)[0]]
                if st.get("prune failed"):
                    full.append({**st, "d logw/d logPb": float("nan"), "rejected (>0.5 dex)": []}); print(name, s, full[-1], flush=True); continue
                gP = np.linspace(X[:, 0].min(), X[:, 0].max(), 50); pP = partial(f, sc, X, 0, gP)
                ge = np.linspace(0, X[:, 1].max(), 50); pe = partial(f, sc, X, 1, ge)
                slopeP = float(np.polyfit(gP, pP, 1)[0])
                u = -np.log10(1 - ge ** 2); b = float(np.polyfit(u, pe, 1)[0])
                resid_e = float(np.std(pe - np.polyval(np.polyfit(u, pe, 1), u)))
                full.append({**st, "active inputs": [NAMES[i] for i in st["active inputs"]],
                             "d logw/d logPb": round(slopeP, 3), "e-curve vs -log(1-e^2): coef": round(b, 3), "e-curve misfit dex": round(resid_e, 4), "rejected (>0.5 dex)": rejected, "median |res| dex": round(float(np.median(np.abs(rr))), 3)})
                print(name, s, full[-1], flush=True)
        else:
            _, coef = ols(X, y, w)
            full = {"a (log Pb)": coef[0], "b (log(1-e^2))": coef[1], "c (log f)": coef[2], "d": coef[3]}
            rr = ols(X, y, w)[0](X) - y; full["rejected (>0.5 dex)"] = [D.psr.values[i] for i in np.where(np.abs(rr) > 0.5)[0]]
            full["median |res| dex"] = float(np.median(np.abs(rr))); print(name, full)
        out[name] = {"cv median |res| dex (per seed)": cv, "full fit": full}
        print(name, "CV median |res| dex:", np.round(cv, 3), flush=True)
    json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1, default=float)
