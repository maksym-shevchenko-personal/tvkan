"""Two real-data tests with a known formula, frozen TV-KAN v3 (same pipeline and robust loss as the pulsar rerun, psr_v3.py)
against pykan. Fixed split 60/20/20 (train/validation/test, permutation seed 0), as the Feynman protocol: spline grid and
sparsity weight chosen on VALIDATION error over seeds 0-4, then seeds 0-9 at the chosen setting reported on TEST.
  transit: exoplanet transit duration, NASA Exoplanet Archive (ps, default_flag=1, tran_flag=1).
           target log10 T14 [h]; inputs log10 P [d], log10 a/R*, k = Rp/R*, b, and 4 distractors
           (Teff/1000, [Fe/H], log10 distance [pc], V mag). Known: T14 = P/pi * asin( sqrt((1+k)^2-b^2) / (a/R* sin i) ), b = a/R* cos i.
  ame:     nuclear binding energy per nucleon, AME2020 (measured values only, A >= 16).
           target B/A [keV]; inputs Z, N, pairing class (+1 even-even, 0 odd A, -1 odd-odd). Known (approx.): Weizsaecker formula.
python gen_v3.py DATA PHASE(sel|final) WORKER NWORKERS"""
import os, sys, json, glob, time
DATA, PHASE, W, NW = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); sys.argv = ["x"]
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
exec(open("psr_v3.py").read().split('if __name__ == "__main__":')[0])
import pandas as pd

GRIDS = [3, 5]; LAMS = [1, 10, 100]
MODEL_DIR = None                        # multipliers on 1e-3 (TV-KAN) and 0.002 (pykan)
WIDTH_H = [10, 5]


def load(name):
    if name == "transit":
        D = pd.read_csv("sync.txt")
        need = ["pl_orbper", "pl_trandur", "pl_ratdor", "pl_ratror", "pl_imppar", "st_teff", "st_met", "sy_dist", "sy_vmag"]
        D = D.dropna(subset=need); D = D[(D.pl_trandur > 0) & (D.pl_ratdor > 1)].reset_index(drop=True)
        X = np.stack([np.log10(D.pl_orbper), np.log10(D.pl_ratdor), D.pl_ratror, D.pl_imppar,
                      D.st_teff / 1000, D.st_met, np.log10(D.sy_dist), D.sy_vmag], 1)
        y = np.log10(D.pl_trandur.values)
        rel = (D.pl_trandurerr1.abs().fillna(0) + D.pl_trandurerr2.abs().fillna(0)) / 2 / D.pl_trandur
        sig = np.sqrt((rel.values / np.log(10)) ** 2 + 0.01 ** 2)
        names = ["log P", "log a/R*", "k", "b", "Teff", "[Fe/H]", "log dist", "V"]; cphys = 0.02   # dex
        ids = D.pl_name.values
    else:
        rows = []
        for ln in open("mass_1.mas20.txt", encoding="latin-1").read().splitlines()[36:]:
            try:
                N = int(ln[4:9]); Z = int(ln[9:14]); A = int(ln[14:19]); el = ln[20:22].strip(); be = ln[54:66].strip()
            except (ValueError, IndexError):
                continue
            if "#" in be or be in ("", "*") or A < 16: continue
            rows.append((Z, N, A, el, float(be)))
        D = pd.DataFrame(rows, columns=["Z", "N", "A", "el", "BA"])
        par = np.where((D.Z % 2 == 0) & (D.N % 2 == 0), 1, np.where((D.Z % 2 == 1) & (D.N % 2 == 1), -1, 0))
        X = np.stack([D.Z.values, D.N.values, par], 1).astype(float); y = D.BA.values
        sig = np.full(len(y), 1.0); names = ["Z", "N", "pairing"]; cphys = 50.0                         # keV per nucleon
        ids = (D.el + "-" + D.A.astype(str)).values
    perm = np.random.default_rng(0).permutation(len(y)); n = len(y)
    split = np.empty(n, int); split[perm[: int(.6 * n)]] = 0; split[perm[int(.6 * n): int(.8 * n)]] = 1; split[perm[int(.8 * n):]] = 2
    w = 1 / sig ** 2; w = w / w.mean()
    return X, y, w, split, names, cphys, ids


def run(meth, g, lf, seed, X, y, w, split, names, cphys, keep_pred=False):
    CUR["grid"] = g; S.GRID = g; CUR["lamf"] = lf; os.environ["PLAM"] = str(PLAM0 * lf); CUR["occam"] = meth != "tvsno"
    tr = split == 0; sc = S.Scaler(X[tr], y[tr]); widths = [X.shape[1]] + WIDTH_H + [1]
    wt = torch.tensor(w[tr], dtype=torch.float32)[:, None]; t0 = time.time()
    f, st = (fit_tvs_v3 if meth in ("tvs", "tvsno") else S.fit_pyk)(sc.x(X[tr]), sc.y(y[tr]), wt, widths, seed, c=cphys / sc.sy)
    if st.get("prune failed"):
        return {"method": meth, "grid": g, "lamf": lf, "seed": seed, "failed": True}
    with torch.no_grad(): pred = sc.inv(f(sc.x(X)))
    r = pred - y
    rms = {k: float(np.sqrt(np.mean(r[split == i] ** 2))) for k, i in (("train", 0), ("val", 1), ("test", 2))}
    med = {k: float(np.median(np.abs(r[split == i]))) for k, i in (("val", 1), ("test", 2))}
    m = f.__closure__[0].cell_contents; edges = {}
    if MODEL_DIR:                                      # the trained network (reads the model only)
        os.makedirs(MODEL_DIR, exist_ok=True); fn = f"{MODEL_DIR}/{meth}_g{g}_l{lf}_s{seed}.pt"
        if meth in ("tvs", "tvsno"): torch.save({"model": m, "state_dict": m.state_dict(), "widths": widths, "scaler": (sc.mx, sc.sx, sc.my, sc.sy)}, fn)
        else: torch.save({"state_dict": m.state_dict(), "width": [w if isinstance(w, int) else list(w) for w in m.width], "grid": g, "k": 3, "scaler": (sc.mx, sc.sx, sc.my, sc.sy)}, fn)
    for l in range(len(widths) - 1):
        for (j, i), (xg, phi) in PS.edge_curves("tvs" if meth == "tvsno" else meth, m, sc, X[tr], l).items():
            if np.std(phi) < 1e-6 * max(1, np.abs(phi).max()): continue
            xphys = xg * sc.sx[i] + sc.mx[i] if l == 0 else xg
            edges[f"L{l}: {names[i] if l == 0 else 'h%d' % i} -> {('h%d' % j) if l < len(widths) - 2 else 'out'}"] = PS.match(xphys, phi)[:2]
    out = {"method": meth, "grid": g, "lamf": lf, "seed": seed, "sec": time.time() - t0, "rms": rms, "median |res|": med,
           "active inputs": [names[i] for i in st["active inputs"]], "nodes": st["active nodes per layer"],
           "edges total": st.get("active edges"), "occam": st.get("occam"), "edges": edges}
    if keep_pred: out["pred"] = [round(float(v), 5) for v in pred]
    return out


if __name__ == "__main__":  # MAIN
    X, y, w, split, names, cphys, ids = load(DATA)
    od = f"out_{DATA}/{PHASE}"; os.makedirs(od, exist_ok=True); MODEL_DIR = f"out_{DATA}/models_{PHASE}"
    if PHASE == "sel":
        jobs = [(m, g, l, s) for s in range(5) for m in ("tvs", "tvsno", "pyk") for g in GRIDS for l in LAMS]
    else:
        best = {}
        for fjs in glob.glob(f"out_{DATA}/sel/*.json"):
            r = json.load(open(fjs))
            if r.get("failed"): continue
            best.setdefault((r["method"], r["grid"], r["lamf"]), []).append(r["rms"]["val"])
        choice = {}
        for (m, g, l), v in best.items():
            sc_ = float(np.median(v)) if len(v) >= 3 else float("inf")
            if m not in choice or sc_ < choice[m][0]: choice[m] = (sc_, g, l)
        json.dump(choice, open(f"out_{DATA}/choice.json", "w"), indent=1)
        jobs = [(m, choice[m][1], choice[m][2], s) for s in range(10) for m in ("tvs", "tvsno", "pyk")]
    for k, (m, g, l, s) in enumerate(jobs):
        if k % NW != W: continue
        fn = f"{od}/{m}_g{g}_l{l}_s{s}.json"
        if os.path.exists(fn): continue
        try:
            r = run(m, g, l, s, X, y, w, split, names, cphys, keep_pred=(PHASE == "final"))
        except Exception as e:
            r = {"method": m, "grid": g, "lamf": l, "seed": s, "failed": True, "error": f"{type(e).__name__}: {e}"}
        json.dump(r, open(fn, "w"), ensure_ascii=False, default=float)
        print(DATA, PHASE, m, g, l, s, r.get("rms"), r.get("active inputs"), flush=True)
