"""Stage 3: three post-Keplerian laws (OMDOT, GAMMA, Shapiro H3) learned TOGETHER with latent masses shared by all laws.
Per system: latent log M and x2 = m2/M (class priors); double pulsar fixed to its Kepler-only masses.
sin i follows from Kepler alone: s = (f/M)^(1/3) / x2  (penalised if > 1).
Each law = TVS-KAN on its free inputs + a learned power of M (linear edge in log M). No relativistic formula is used.
python psr_stage3.py TABLE OUT.json SEED0 NSEEDS"""
import json, os, sys
os.makedirs("model", exist_ok=True)
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tvs_kan import TVSKAN
from tvs_run import anneal, structure
import psr_stage1 as S

torch.set_num_threads(int(os.environ.get("THREADS", 1)))
GRID = int(os.environ.get("GRID", 3)); LAM = float(os.environ.get("LAM", 0.1))
MPRI = {"NS": (2.7, 0.06, 0.48, 0.03), "CO": (2.2, 0.08, 0.36, 0.10), "He": (1.65, 0.06, 0.15, 0.06), "UL": (1.43, 0.05, 0.02, 0.02)}
MPRI_UNK = (2.0, 0.15, 0.30, 0.15)
DP = ("J0737-3039A", 2.5861, 1.2485 / 2.5861)       # Kepler-only masses of the double pulsar
X2MAX = 0.7


def load(csv):
    D = pd.read_csv(csv); D = D[D.flag.isna()].copy()
    D = D[(D.psr != "J0737-3039B") & (D.OMDOT / D.OMDOT_err >= 3)].copy()
    ht = D.psr == "J1915+1606"; D.loc[ht, "GAMMA_err"] = D.loc[ht, "GAMMA_err"] * 1e3   # same unit fix as the value
    D = D.reset_index(drop=True)
    pri = np.array([MPRI.get(c, MPRI_UNK) for c in D.ctype.fillna("?")], dtype=float)
    return D, pri


class Latent(torch.nn.Module):
    def __init__(self, D, pri):
        super().__init__()
        self.lm0 = torch.tensor(np.log10(pri[:, 0]), dtype=torch.float32); self.slm = torch.tensor(pri[:, 1], dtype=torch.float32)
        self.x0 = torch.tensor(pri[:, 2], dtype=torch.float32); self.sx = torch.tensor(pri[:, 3], dtype=torch.float32)
        self.dm = torch.nn.Parameter(torch.zeros(len(D))); self.dx = torch.nn.Parameter(torch.zeros(len(D)))
        self.fix = torch.tensor((D.psr == DP[0]).values)
    def logM(self):
        v = self.lm0 + self.dm * self.slm
        return torch.where(self.fix, torch.full_like(v, float(np.log10(DP[1]))), v)
    def x2(self):
        v = (self.x0 + self.dx * self.sx).clamp(1e-3, X2MAX)
        return torch.where(self.fix, torch.full_like(v, DP[2]), v)
    def prior(self): return (self.dm ** 2 + self.dx ** 2).sum()


class Law(torch.nn.Module):
    """log10 y = TVS-KAN(free inputs, standardised) + p * log10 M"""
    def __init__(self, n_in, seed):
        super().__init__()
        self.k = TVSKAN([n_in, 2, 1], grid=GRID, seed=seed, init="permuted", squash="range")
        self.p = torch.nn.Parameter(torch.zeros(1))
    def forward(self, z, lm): return self.k(z)[:, 0] + self.p * lm


def std(t, ref):
    m, s = ref.mean(0, keepdim=True), ref.std(0, keepdim=True).clamp_min(1e-6)
    return (t - m) / s


def build(D):
    lp = torch.tensor(np.log10(D.PB.values), dtype=torch.float32); e = torch.tensor(D.ECC.values, dtype=torch.float32)
    lps = torch.tensor(np.log10(D.P0.values), dtype=torch.float32); ldm = torch.tensor(np.log10(D.DM.values), dtype=torch.float32)
    lf = torch.tensor(np.log10(D.massfn.values), dtype=torch.float32)
    obs = {}
    for key, col, ecol in [("omdot", "OMDOT", "OMDOT_err"), ("gamma", "GAMMA_fixed", "GAMMA_err"), ("h3", "H3", "H3_err")]:
        v, er = D[col].values, D[ecol].values
        ok = np.isfinite(v) & np.isfinite(er) & (v > 0) & (v / er >= 3)
        idx = np.where(ok)[0]
        y = np.log10(v[idx]); sg = np.sqrt((er[idx] / v[idx] / np.log(10)) ** 2 + 0.02 ** 2)
        obs[key] = (torch.tensor(idx), torch.tensor(y, dtype=torch.float32), torch.tensor(sg, dtype=torch.float32))
    return lp, e, lps, ldm, lf, obs


def run(D, pri, seed):
    torch.manual_seed(seed)
    lp, e, lps, ldm, lf, obs = build(D)
    lat = Latent(D, pri)
    laws = {"omdot": Law(5, seed), "gamma": Law(3, seed + 100), "h3": Law(2, seed + 200)}
    def feats(key):
        x2 = lat.x2(); lm = lat.logM()
        s = (10 ** ((lf - lm) / 3)) / x2                             # Kepler: sin i
        idx = obs[key][0]
        if key == "omdot": Z = torch.stack([lp, e, x2, lps, ldm], 1)
        elif key == "gamma": Z = torch.stack([lp, e, x2], 1)
        else: Z = torch.stack([s.clamp(max=1.0), x2], 1)
        Z = Z[idx]
        return std(Z, Z.detach()), lm[idx], s
    ystat = {k: (v[1].mean(), v[1].std()) for k, v in obs.items()}
    def loss_fn(reg=True):
        L = 0
        for k, law in laws.items():
            Z, lm, s = feats(k); idx, y, sg = obs[k]; my, sy = ystat[k]
            r = (law(Z, lm) - (y - my) / sy) / (sg / sy)
            L = L + S.rho(r, 3.0).mean()
            if reg: L = L + LAM * sum(l.coef.abs().mean() + l.base.abs().mean() for l in law.k.layers) + 1e-2 * law.k.repulsion()
        L = L + lat.prior() / len(D) + 10 * torch.relu(s - 1).pow(2).sum()
        return L
    params = [p for law in laws.values() for p in law.parameters()] + list(lat.parameters())
    for law, k in zip(laws.values(), laws):
        Z, _, _ = feats(k); law.k.update_ranges(Z.detach())
    opt = torch.optim.LBFGS(params, lr=1, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
    good = [p.detach().clone() for p in params]
    for st in range(200):
        for law in laws.values(): anneal(law.k, st / 200)
        def closure():
            opt.zero_grad(); l = loss_fn(); l.backward(); return l
        opt.step(closure)
        if not all(torch.isfinite(p).all() for p in params):
            for p, g in zip(params, good): p.data.copy_(g)
            opt = torch.optim.LBFGS(params, lr=0.5, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
            continue
        good = [p.detach().clone() for p in params]
        if st % 5 == 0:
            for k, law in laws.items():
                Z, _, _ = feats(k); Z = Z.detach(); law.k.accumulate(Z)
                if st < 80: law.k.update_ranges(Z, rate=0.5)
    for k, law in laws.items():
        anneal(law.k, 1.0); Z, _, _ = feats(k); law.k.prune(Z.detach())
    opt = torch.optim.LBFGS(params, lr=1, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
    for st in range(100):
        def closure():
            opt.zero_grad(); l = loss_fn(reg=False); l.backward(); return l
        opt.step(closure)
    # ---- report
    out = {"seed": seed}
    names = {"omdot": ["log Pb", "e", "x2", "log P_spin", "log DM"], "gamma": ["log Pb", "e", "x2"], "h3": ["sin i", "x2"]}
    with torch.no_grad():
        for k, law in laws.items():
            Z, lm, s = feats(k); idx, y, sg = obs[k]; my, sy = ystat[k]
            pred = law(Z, lm) * sy + my
            st_ = structure([getattr(law.k, f"mask{l}") for l in range(2)], thr=0.5)
            # local log-derivatives w.r.t. log Pb (omdot, gamma) by finite differences
            dP = None
            if k in ("omdot", "gamma"):
                h = 1e-2; Zp, Zm = Z.clone(), Z.clone()
                ref = torch.stack([lp, e], 1)[idx]; sdev = ref.std(0)[0]
                Zp[:, 0] += h / sdev; Zm[:, 0] -= h / sdev
                dP = float(torch.median((law(Zp, lm) - law(Zm, lm)) * sy / (2 * h)))
            out[k] = {"n": int(len(idx)), "active": [names[k][i] for i in st_["active inputs"]],
                      "power of M (p)": float(law.p) * float(sy), "dlog/dlogPb": dP,
                      "median |res| dex": float((pred - y).abs().median()),
                      "rejected": list(D.psr.values[idx.numpy()][((pred - y).abs() > 0.3).numpy()])}
        out["M"] = dict(zip(D.psr.values, (10 ** lat.logM()).numpy().round(4).tolist()))
        out["x2"] = dict(zip(D.psr.values, lat.x2().numpy().round(4).tolist()))
        out["sin i"] = dict(zip(D.psr.values, ((10 ** ((lf - lat.logM()) / 3)) / lat.x2()).numpy().round(4).tolist()))
    return out


if __name__ == "__main__":
    table, outf, s0, ns = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    D, pri = load(table); res = []
    for seed in range(s0, s0 + ns):
        r = run(D, pri, seed); res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("M", "x2", "sin i")}, ensure_ascii=False), flush=True)
        json.dump(res, open(outf, "w"), ensure_ascii=False, indent=1)
