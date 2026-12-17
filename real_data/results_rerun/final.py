"""Final runs at the CV-chosen grid and sparsity weight, 10 seeds per method; resumable, one (method, seed) per file.
python final.py WORKER NWORKERS"""
import sys, os, json, glob
W, NW = int(sys.argv[1]), int(sys.argv[2]); sys.argv = ["x"]
exec(open("psr_v3.py").read().split('if __name__ == "__main__":')[0])
D, X, y, sig = S.load("pulsar_omdot_table.csv"); w = 1 / sig ** 2; w = w / w.mean()
best = {}
for f in glob.glob("cv/*.json"):
    r = json.load(open(f)); k = r["method"]; v = float(np.nanmedian(r["cv"]))
    if k not in best or v < best[k][0]: best[k] = (v, r["grid"], r["lamf"])
json.dump(best, open("cv_choice.json", "w"), indent=1)
os.makedirs("final", exist_ok=True)
jobs = [(m, s) for s in range(10) for m in ("tvs", "pyk")]
for k, (meth, s) in enumerate(jobs):
    if k % NW != W: continue
    out = f"final/{meth}_s{s}.json"
    if os.path.exists(out): continue
    _, g, lf = best[meth]; CUR["grid"] = g; S.GRID = g; CUR["lamf"] = lf; os.environ["PLAM"] = str(PLAM0 * lf)
    recs = []
    for scale in ("log", "lin"):
        Xs, names = X.copy(), list(S.NAMES)
        if scale == "lin": Xs[:, 0] = 10 ** Xs[:, 0]; names[0] = "Pb [d]"
        r = PS.run(meth, s, Xs, y, w, D, names); r["Pb scale"] = scale; r["grid"] = g; r["lambda multiplier"] = lf
        if scale == "log" and not r.get("failed"):
            sc = S.Scaler(X, y)
            f, st = (fit_tvs_v3 if meth == "tvs" else S.fit_pyk)(sc.x(X), sc.y(y), torch.tensor(w, dtype=torch.float32)[:, None], [5, 2, 1], s, c=S.C / sc.sy)
            if not st.get("prune failed"):
                gP = np.linspace(X[:, 0].min(), X[:, 0].max(), 50); pP = S.partial(f, sc, X, 0, gP)
                ge = np.linspace(0, X[:, 1].max(), 50); pe = S.partial(f, sc, X, 1, ge); u = -np.log10(1 - ge ** 2)
                with torch.no_grad(): rr = sc.inv(f(sc.x(X))) - y
                os.makedirs("models", exist_ok=True); mm = f.__closure__[0].cell_contents
                torch.save({"model": mm, "state_dict": mm.state_dict()} if meth != "pyk" else {"state_dict": mm.state_dict(), "width": [w if isinstance(w, int) else list(w) for w in mm.width]}, f"models/{meth}_s{s}.pt")
                r.update({"structure": {k2: v for k2, v in st.items()}, "d logw/d logPb": float(np.polyfit(gP, pP, 1)[0]),
                          "e-curve coef vs -log(1-e^2)": float(np.polyfit(u, pe, 1)[0]),
                          "e-curve misfit dex": float(np.std(pe - np.polyval(np.polyfit(u, pe, 1), u))),
                          "median |res| dex": float(np.median(np.abs(rr))), "rejected (>0.5 dex)": list(D.psr.values[np.abs(rr) > 0.5])})
        recs.append(r)
    json.dump(recs, open(out, "w"), ensure_ascii=False, indent=1, default=float)
    print(meth, s, json.dumps(recs[0].get("active inputs")), flush=True)
