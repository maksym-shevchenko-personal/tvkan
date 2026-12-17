"""Pulsars, TV-KAN v3 WITHOUT the Occam step: lambda by 5-fold CV (grid 3, seeds 0-4), then 10 seeds as final.py.
python tvsno.py PHASE(cv|final) WORKER NWORKERS"""
import sys, os, json, glob
PH, W, NW = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); sys.argv = ["x"]
exec(open("psr_v3.py").read().split('if __name__ == "__main__":')[0])
CUR["occam"] = False; CUR["grid"] = 3; S.GRID = 3
D, X, y, sig = S.load("pulsar_omdot_table.csv"); w = 1 / sig ** 2; w = w / w.mean()
folds = np.random.default_rng(0).permutation(len(y)) % 5
os.makedirs("cvno", exist_ok=True); os.makedirs("finalno", exist_ok=True)
if PH == "cv":
    for k, lf in enumerate([1, 10, 100, 300, 1000]):
        if k % NW != W or os.path.exists(f"cvno/l{lf}.json"): continue
        CUR["lamf"] = lf; r = cv(fit_tvs_v3, X, y, w, range(5), folds)
        json.dump({"lamf": lf, "cv": r}, open(f"cvno/l{lf}.json", "w")); print("cv", lf, np.round(r, 3), flush=True)
else:
    best = min((json.load(open(f)) for f in glob.glob("cvno/*.json")), key=lambda r: np.nanmedian(r["cv"]))
    CUR["lamf"] = best["lamf"]; print("chosen lambda x", best["lamf"], flush=True)
    for s in range(10):
        if s % NW != W: continue
        recs = []
        for scale in ("log", "lin"):
            Xs, names = X.copy(), list(S.NAMES)
            if scale == "lin": Xs[:, 0] = 10 ** Xs[:, 0]; names[0] = "Pb [d]"
            r = PS.run("tvs", s, Xs, y, w, D, names); r["Pb scale"] = scale; r["lambda multiplier"] = best["lamf"]
            if scale == "log":
                sc = S.Scaler(X, y); f, st = fit_tvs_v3(sc.x(X), sc.y(y), torch.tensor(w, dtype=torch.float32)[:, None], [5, 2, 1], s, c=S.C / sc.sy)
                gP = np.linspace(X[:, 0].min(), X[:, 0].max(), 50); pP = S.partial(f, sc, X, 0, gP)
                ge = np.linspace(0, X[:, 1].max(), 50); pe = S.partial(f, sc, X, 1, ge); u = -np.log10(1 - ge ** 2)
                with torch.no_grad(): rr = sc.inv(f(sc.x(X))) - y
                os.makedirs("models", exist_ok=True); mm = f.__closure__[0].cell_contents
                torch.save({"model": mm, "state_dict": mm.state_dict()} if True else None, f"models/tvsno_s{s}.pt")
                r.update({"structure": st, "d logw/d logPb": float(np.polyfit(gP, pP, 1)[0]), "e-curve coef vs -log(1-e^2)": float(np.polyfit(u, pe, 1)[0]),
                          "median |res| dex": float(np.median(np.abs(rr))), "rejected (>0.5 dex)": list(D.psr.values[np.abs(rr) > 0.5])})
            recs.append(r)
        json.dump(recs, open(f"finalno/tvsno_s{s}.json", "w"), default=float); print("final", s, recs[0]["active inputs"], flush=True)
