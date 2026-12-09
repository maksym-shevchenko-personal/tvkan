"""Stage 2: the total mass of each binary is a LATENT variable learned together with the law.
log10 OMDOT = KAN(log Pb, e, log M, log P_spin, log DM)   (last two physically irrelevant)
Latent log M_i = prior mean of its companion class + delta_i, penalised by (delta_i / sigma_class)^2.
Absolute mass scale: the double pulsar's total mass is fixed to its Kepler-only value (no relativity used).
python psr_stage2.py TABLE OUT.json METHOD(tvs|pyk) SEED0 NSEEDS"""
import json, os, sys
os.makedirs("model", exist_ok=True)
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tvs_kan import TVSKAN
from tvs_run import anneal, structure
import psr_stage1 as S
import psr_symbolic as PS

torch.set_num_threads(int(os.environ.get("THREADS", 1)))
GRID = int(os.environ.get("GRID", 3)); LAM = float(os.environ.get("LAM", 0.3)); SQUASH = os.environ.get("SQUASH", "range"); LATENT = int(os.environ.get("LATENT", 0)); MLIN = int(os.environ.get("MLIN", 1)); SIGMEAS = None
NAMES = ["log Pb", "e", "log M"]
# astrophysical priors on the TOTAL mass, by companion class (pulsar ~1.4 Msun + typical companion); log10 mean, sigma [dex]
PRIOR = {"NS": (np.log10(2.7), 0.06), "CO": (np.log10(2.2), 0.08), "He": (np.log10(1.65), 0.06), "UL": (np.log10(1.43), 0.05)}
PRIOR_UNKNOWN = (np.log10(2.0), 0.15)
M_DP_KEPLER = 2.5861     # double pulsar, Kepler + geometry only (stage "variant 2")
# name: (period [d], e, anomaly ["/cy], error ["/cy]); SOLAR=modern -> Mercury 1765-1937 obs. minus Newtonian (Sciama table);
# SOLAR=newcomb -> Newcomb residuals e*dpi/dt quoted by Einstein (1915), divided by e (Venus omitted: e*dpi/dt < 0)
SOLAR_SETS = {"modern": {"Mercury": (87.9691, 0.205630, 42.587, 0.5)},
              "newcomb": {"Mercury": (87.9691, 0.205630, 8.48 / 0.205630, 0.43 / 0.205630),
                          "Earth": (365.2564, 0.016709, 0.10 / 0.016709, 0.13 / 0.016709),
                          "Mars": (686.98, 0.093405, 0.75 / 0.093405, 0.35 / 0.093405)}}
SOLAR = os.environ.get("SOLAR", "modern")


def load(csv):
    D, X5, y, sig = S.load(csv)
    pri = np.array([PRIOR.get(c, PRIOR_UNKNOWN) for c in D.ctype.fillna("?")])
    anchor = (D.psr.values == "J0737-3039A")
    pri[anchor] = (np.log10(M_DP_KEPLER), 1e-4)
    X = np.stack([X5[:, 0], X5[:, 1], pri[:, 0]], 1)
    rows, ys, ss, ps, names = [], [], [], [], []
    for nm, (P, e, an, er) in SOLAR_SETS.get(SOLAR, {}).items():
        if an <= 0: continue
        rows.append([np.log10(P), e, 0.0]); ys.append(np.log10(an / 3600 / 100))          # -> deg/yr
        ss.append(np.sqrt((er / an / np.log(10)) ** 2 + 0.01 ** 2)); ps.append((0.0, 1e-4)); names.append(nm)
    if rows:
        X = np.vstack([X, rows]); y = np.concatenate([y, ys]); sig = np.concatenate([sig, ss]); pri = np.vstack([pri, ps])
        extra = pd.DataFrame({"psr": names, "ctype": "SUN", "OMDOT": [10 ** v for v in ys],
                              "OMDOT_err": [10 ** v * s_ * np.log(10) for v, s_ in zip(ys, ss)]})
        D = pd.concat([D, extra], ignore_index=True); anchor = np.concatenate([anchor, np.zeros(len(rows), bool)])
    return D, X, y, sig, pri, anchor


class LatentMass(torch.nn.Module):
    def __init__(self, pri):
        super().__init__()
        self.mu = torch.tensor(pri[:, 0], dtype=torch.float32); self.sd = torch.tensor(pri[:, 1], dtype=torch.float32)
        self.delta = torch.nn.Parameter(torch.zeros(len(pri)))
    def logM(self): return self.mu + self.delta * self.sd       # delta in units of the prior width
    def penalty(self): return (self.delta ** 2).mean()


def inputs(X, lm, mx, sx):
    Z = torch.tensor((X - mx) / sx, dtype=torch.float32).clone()
    Z[:, 2] = (lm - mx[2]) / sx[2]
    return Z


def fit(method, X, y, w, pri, seed, c):
    mx, sx = X.mean(0), X.std(0); my, sy = y.mean(), y.std()
    yt = torch.tensor((y - my) / sy, dtype=torch.float32)[:, None]; wt = torch.tensor(w, dtype=torch.float32)[:, None]
    lat = LatentMass(pri); torch.manual_seed(seed)
    widths = [3, 2, 1]
    if method == "tvs":
        m = TVSKAN(widths, grid=GRID, seed=seed, init="permuted", squash=SQUASH)
        if MLIN:   # mass edge restricted to a straight line in log M (any power law); everything else free
            m.p = torch.nn.Parameter(torch.zeros(1)); m._fwd = m.forward
            def fwd_lin(z, m=m):
                z0 = z.clone(); z0[:, 2] = 0.0
                return m._fwd(z0) + m.p * z[:, 2:3]
            m.forward = fwd_lin
        if SQUASH == "range": m.update_ranges(inputs(X, lat.logM().detach(), mx, sx))
        params = list(m.parameters()) + (list(lat.parameters()) if LATENT else [])
        def closure(st):
            anneal(m, st / 200); z = inputs(X, lat.logM(), mx, sx)
            loss = (wt * S.rho(m(z) - yt, c)).mean() + LAM * sum(l.coef.abs().mean() + l.base.abs().mean() for l in m.layers) \
                + 1e-2 * m.repulsion() + lat.penalty() / len(y)
            opt.zero_grad(); loss.backward(); return loss
        opt = torch.optim.LBFGS(params, lr=1, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
        good = {k: v.clone() for k, v in m.state_dict().items()}; gd = lat.delta.detach().clone()
        for st in range(200):
            opt.step(lambda: closure(st))
            if not all(torch.isfinite(p).all() for p in params):
                m.load_state_dict(good); lat.delta.data.copy_(gd)
                opt = torch.optim.LBFGS(params, lr=0.5, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
                continue
            good = {k: v.clone() for k, v in m.state_dict().items()}; gd = lat.delta.detach().clone()
            if st % 5 == 0:
                z = inputs(X, lat.logM().detach(), mx, sx); m.accumulate(z)
                if SQUASH == "range" and st < 80: m.update_ranges(z, rate=0.5)
        anneal(m, 1.0); m.prune(inputs(X, lat.logM().detach(), mx, sx))
        params = [p for l in m.layers for p in l.parameters()] + [m.bias] + ([m.p] if MLIN else []) + (list(lat.parameters()) if LATENT else [])
        def refit(st):
            loss = (wt * S.rho(m(inputs(X, lat.logM(), mx, sx)) - yt, c)).mean() + lat.penalty() / len(y)
            opt.zero_grad(); loss.backward(); return loss
        opt = torch.optim.LBFGS(params, lr=1, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
        for st in range(100): opt.step(lambda: refit(st))
        st = structure([getattr(m, f"mask{l}") for l in range(2)], thr=0.5)
        fwd = lambda z: m(z)
        if not LATENT:
            # step 2: law frozen; each system's mass from its own OMDOT (measurement error + 0.01 dex model error) and prior
            for p in m.parameters(): p.requires_grad_(False)
            sg = torch.tensor(np.sqrt(SIGMEAS ** 2 + 0.01 ** 2) / sy, dtype=torch.float32)[:, None]
            optd = torch.optim.LBFGS([lat.delta], lr=1, max_iter=500, line_search_fn="strong_wolfe")
            def post():
                r = (m(inputs(X, lat.logM(), mx, sx)) - yt) / sg
                loss = S.rho(r, 3.0).sum() + 0.5 * (lat.delta ** 2).sum()     # robust likelihood, Gaussian prior
                optd.zero_grad(); loss.backward(); return loss
            for _ in range(5): optd.step(post)
    else:
        raise NotImplementedError("pykan has no hook for latent inputs; TVS-KAN only here")
    return m, fwd, lat, st, (mx, sx, my, sy)


def derivs(fwd, X, lm, norm):
    """Local exponents d log w / d log Pb and d log w / d log M at every system (finite differences)."""
    mx, sx, my, sy = norm; out = []
    for j in (0, 2):
        h = 1e-2
        with torch.no_grad():
            Xp, Xm = X.copy(), X.copy()
            zp = inputs(Xp, lm, mx, sx); zm = inputs(Xm, lm, mx, sx)
            zp[:, j] += h / sx[j]; zm[:, j] -= h / sx[j]
            out.append(((fwd(zp) - fwd(zm))[:, 0].numpy() * sy / (2 * h)))
    return out


if __name__ == "__main__":
    table, outf, method, s0, ns = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    D, X, y, sig, pri, anchor = load(table)
    SIGMEAS = (D.OMDOT_err / D.OMDOT / np.log(10)).values
    w = 1 / sig ** 2; w = w / w.mean(); res = []
    for seed in range(s0, s0 + ns):
        m, fwd, lat, st, norm = fit(method, X, y, w, pri, seed, c=S.C / y.std())
        lm = lat.logM().detach()
        dP, dM = derivs(fwd, X, lm, norm)
        with torch.no_grad(): pred = fwd(inputs(X, lm, norm[0], norm[1]))[:, 0].numpy() * norm[3] + norm[2]
        r = pred - y
        # symbolic stage on every surviving edge, in physical variables
        class Sc:  # adapter for PS.edge_curves
            pass
        sc = S.Scaler(X, y); sc.mx, sc.sx = norm[0], norm[1]
        Xl = X.copy(); Xl[:, 2] = lm.numpy()
        edges = {}
        for l in range(2):
            for (j, i), (xg, phi) in PS.edge_curves("tvs", m, sc, Xl, l).items():
                if np.std(phi) < 1e-9: continue
                xphys = xg * norm[1][i] + norm[0][i] if l == 0 else xg
                edges[f"L{l}: {NAMES[i] if l == 0 else 'h%d' % i} -> {'h%d' % j if l == 0 else 'out'}"] = PS.match(xphys, phi)
        rec = {"seed": seed, "active inputs": [NAMES[i] for i in st["active inputs"]], "nodes": st["active nodes per layer"],
               "dlogw/dlogPb median": float(np.median(dP)), "dlogw/dlogM median": float(np.median(dM)),
               "median |res| dex": float(np.median(np.abs(r))), "rejected (>0.5 dex)": list(D.psr.values[np.abs(r) > 0.5]),
               "latent M": dict(zip(D.psr.values, np.round(10 ** lm.numpy(), 4).tolist())),
               "delta/sigma": dict(zip(D.psr.values, np.round(lat.delta.detach().numpy(), 2).tolist())), "edges": edges}
        res.append(rec); print(json.dumps({k: v for k, v in rec.items() if k not in ("latent M", "delta/sigma")}, ensure_ascii=False), flush=True)
    json.dump(res, open(outf, "w"), ensure_ascii=False, indent=1)
