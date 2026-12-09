"""Appendix C rerun: binary-pulsar stage 1 (which observables, in which form) with the FROZEN TV-KAN v3.
The method file tvs_kan.py is the frozen v3 (sha256 ab7d5d76...). The pipeline below mirrors tvs_run2.tvs() with the
v3 configuration (attribution saliency/NMS, raw-saliency tensors, attribution pruning at 3%, bake, two-phase grid,
Occam step = delete-or-merge with 60 refit steps and tolerance max(1.5x, +0.03), final 100-step refit).
The only change is the data term: weighted Cauchy loss (the pulsar data have outliers and per-system errors), used in
training, every refit and the Occam acceptance test. pykan and the hand-chosen robust fit as before.
The sparsity weight of each network is chosen by 5-fold cross-validation over x0.3/1/3 of its default (as the
validation choice on the Feynman set).
python psr_v3.py OUT.json [SEEDS] [METHODS=tvs,pyk,ols]"""
import os, sys, json, math, time
os.environ.update(SAL="attr", TENS="raw", NMS="attr")          # read by tvs_kan at construction (frozen v3 config)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import psr_stage1 as S
import psr_symbolic as PS
from tvs_kan import TVSKAN
from tvs_run import anneal, structure

torch.set_num_threads(1)
GRID = int(os.environ.get("GRID", 5)); PTHR = 0.03; ASTEPS = 60; ATOL = 0.03; LAM0 = 1e-3; PLAM0 = 0.002; LAMF = [0.3, 1.0, 3.0]
S.GRID = GRID


def lbfgs(params, closure, steps, lr=1.0):
    opt = torch.optim.LBFGS(params, lr=lr, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
    for st in range(steps):
        opt.step(lambda: closure(st))


def fit_tvs_v3(xt, yt, wt, widths, seed, lam=None, c=1.0):
    lam = LAM0 * CUR["lamf"] if lam is None else lam
    data = lambda: (wt * S.rho(m(xt) - yt, c)).mean()
    err = lambda: float(c * math.sqrt(float(data())))           # robust analogue of the normalised RMSE (y standardised)
    torch.manual_seed(seed); m = TVSKAN(widths, grid=CUR["grid"], seed=seed, init="permuted", squash="tanh", sal_mode="attr")
    def closure(st):
        anneal(m, st / 200)
        loss = data() + lam * sum(l.coef.abs().mean() + l.base.abs().mean() for l in m.layers) + 1e-2 * m.repulsion()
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
        if st % 5 == 0: m.accumulate(xt)
    anneal(m, 1.0); m.prune(xt, thr=PTHR); m.bake(); m.to_range(xt)
    params = [p for l in m.layers for p in l.parameters()] + [m.bias]
    def refit(st):
        loss = data(); m.zero_grad(); loss.backward(); return loss
    lbfgs(params, refit, 100)
    # Occam step (as tvs_run2.ablate2, robust loss)
    done = 0
    for l in (range(1, len(widths) - 1) if CUR.get("occam", True) else []):
        _, N = m.attribution(xt)
        mi, mo = getattr(m, f"mask{l - 1}"), getattr(m, f"mask{l}")
        alive = lambda: [int(i) for i in torch.nonzero((mi.sum(1) > 0) & (mo.sum(0) > 0))[:, 0]]
        for r in sorted(alive(), key=lambda i: float(N[l][i])):
            al = alive()
            if r not in al or len(al) <= 1: continue
            with torch.no_grad():
                h = xt
                for k in range(l):
                    e = m.layers[k].edges(h); gv = m.votes(k) * getattr(m, f"mask{k}"); h = (e * gv[None]).sum(-1)
                hc = h - h.mean(0); hc = hc / hc.norm(dim=0).clamp_min(1e-12); cor = (hc[:, [r]] * hc).sum(0).abs()
            share = lambda s: bool(((mi[s] > 0) & (mi[r] > 0)).any() or ((mo[:, s] > 0) & (mo[:, r] > 0)).any())
            cands = [None] + sorted([s for s in al if s != r and share(s)], key=lambda s: -float(cor[s]))[:1]
            base = err(); state = {k: v.clone() for k, v in m.state_dict().items()}
            for s in cands:
                if s is not None:
                    mi[s, :] = torch.maximum(mi[s, :], mi[r, :]); mo[:, s] = torch.maximum(mo[:, s], mo[:, r])
                mi[r, :] = 0; mo[:, r] = 0
                lbfgs(params, refit, ASTEPS)
                new = err()
                if math.isfinite(new) and new <= max(1.5 * base, base + ATOL):
                    done += 1; break
                m.load_state_dict(state)
    if done: lbfgs(params, refit, 100)
    st = structure([getattr(m, f"mask{l}") for l in range(len(widths) - 1)], thr=0.5); st["occam"] = done
    return (lambda x: m(x)), st


CUR = {"lamf": 1.0, "grid": GRID}
S.fit_tvs = fit_tvs_v3           # psr_symbolic calls S.fit_tvs


def cv(fn, X, y, w, seeds, folds):
    out = []
    for s in seeds:
        res = np.zeros_like(y)
        for k in range(5):
            tr, te = folds != k, folds == k
            sc = S.Scaler(X[tr], y[tr])
            f, st = fn(sc.x(X[tr]), sc.y(y[tr]), torch.tensor(w[tr], dtype=torch.float32)[:, None], [5, 2, 1], s, c=S.C / sc.sy)
            with torch.no_grad(): res[te] = sc.inv(f(sc.x(X[te]))) - y[te]
        out.append(float(np.nanmedian(np.abs(res))))
    return out


if __name__ == "__main__":
    outf = sys.argv[1]; NS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    METHODS = (sys.argv[3] if len(sys.argv) > 3 else "tvs,pyk,ols").split(",")
    D, X, y, sig = S.load("pulsar_omdot_table.csv"); w = 1 / sig ** 2; w = w / w.mean()
    folds = np.random.default_rng(0).permutation(len(y)) % 5; seeds = range(NS); out = {"systems": int(len(y))}
    print("systems:", len(y), flush=True)
    if "ols" in METHODS:
        _, coef = S.ols(X, y, w); out["OLS hand-chosen form"] = {"a (log Pb)": coef[0], "b (log(1-e^2))": coef[1], "c (log f)": coef[2]}
        res = np.zeros_like(y)
        for k in range(5):
            tr, te = folds != k, folds == k; pred, _ = S.ols(X[tr], y[tr], w[tr]); res[te] = pred(X[te]) - y[te]
        out["OLS hand-chosen form"]["cv"] = float(np.median(np.abs(res))); print("OLS", out["OLS hand-chosen form"], flush=True)
    for meth in [m for m in METHODS if m != "ols"]:
        t0 = time.time(); sel = {}
        for lf in LAMF:
            CUR["lamf"] = lf; os.environ["PLAM"] = str(PLAM0 * lf)
            fn = fit_tvs_v3 if meth == "tvs" else S.fit_pyk
            sel[lf] = cv(fn, X, y, w, seeds, folds)
            print(meth, "lambda x", lf, "CV median |res| dex per seed:", np.round(sel[lf], 3), f"({time.time() - t0:.0f} s)", flush=True)
        best = min(LAMF, key=lambda lf: np.nanmedian(sel[lf])); CUR["lamf"] = best; os.environ["PLAM"] = str(PLAM0 * best)
        recs = []
        for scale in ("log", "lin"):
            Xs, names = X.copy(), list(S.NAMES)
            if scale == "lin": Xs[:, 0] = 10 ** Xs[:, 0]; names[0] = "Pb [d]"
            for s in seeds:
                r = PS.run(meth, s, Xs, y, w, D, names); r["Pb scale"] = scale
                if scale == "log" and not r.get("failed"):           # slope and e-curve from the fitted network, as stage 1
                    sc = S.Scaler(X, y)
                    f, st = (fit_tvs_v3 if meth == "tvs" else S.fit_pyk)(sc.x(X), sc.y(y), torch.tensor(w, dtype=torch.float32)[:, None], [5, 2, 1], s, c=S.C / sc.sy)
                    if not st.get("prune failed"):
                        gP = np.linspace(X[:, 0].min(), X[:, 0].max(), 50); pP = S.partial(f, sc, X, 0, gP)
                        ge = np.linspace(0, X[:, 1].max(), 50); pe = S.partial(f, sc, X, 1, ge); u = -np.log10(1 - ge ** 2)
                        with torch.no_grad(): rr = sc.inv(f(sc.x(X))) - y
                        r.update({"edges total": st["active edges"] if "active edges" in st else None, "occam": st.get("occam"),
                                  "d logw/d logPb": float(np.polyfit(gP, pP, 1)[0]), "e-curve coef vs -log(1-e^2)": float(np.polyfit(u, pe, 1)[0]),
                                  "e-curve misfit dex": float(np.std(pe - np.polyval(np.polyfit(u, pe, 1), u))),
                                  "median |res| dex": float(np.median(np.abs(rr))), "rejected (>0.5 dex)": list(D.psr.values[np.abs(rr) > 0.5])})
                recs.append(r); print(meth, json.dumps(r, ensure_ascii=False, default=float), flush=True)
        out[meth] = {"lambda multiplier (CV)": best, "cv per multiplier": sel, "runs": recs}
        json.dump(out, open(outf, "w"), ensure_ascii=False, indent=1, default=float)
    json.dump(out, open(outf, "w"), ensure_ascii=False, indent=1, default=float)
    print("done", flush=True)
