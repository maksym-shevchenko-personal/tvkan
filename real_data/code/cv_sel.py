"""Selection of spline grid and sparsity weight by 5-fold CV (5 seeds), per method; resumable, one config per file.
python cv_sel.py WORKER NWORKERS"""
import sys, os, json, time
W, NW = int(sys.argv[1]), int(sys.argv[2]); sys.argv = ["x"]
exec(open("psr_v3.py").read().split('if __name__ == "__main__":')[0])
D, X, y, sig = S.load("pulsar_omdot_table.csv"); w = 1 / sig ** 2; w = w / w.mean()
folds = np.random.default_rng(0).permutation(len(y)) % 5
TVL = [1, 10, 100, 300, 1000]; PYL = [1, 10, 100, 300]        # multipliers on 1e-3 (TV-KAN) and 0.002 (pykan)
CFG = [("tvs", g, l) for g in (3, 5) for l in TVL] + [("pyk", g, l) for g in (3, 5) for l in PYL]
os.makedirs("cv", exist_ok=True)
for k, (meth, g, lf) in enumerate(CFG):
    if k % NW != W: continue
    out = f"cv/{meth}_g{g}_l{lf}.json"
    if os.path.exists(out): continue
    CUR["grid"] = g; S.GRID = g; CUR["lamf"] = lf; os.environ["PLAM"] = str(PLAM0 * lf); t = time.time()
    r = cv(fit_tvs_v3 if meth == "tvs" else S.fit_pyk, X, y, w, range(5), folds)
    json.dump({"method": meth, "grid": g, "lamf": lf, "cv": r, "sec": time.time() - t}, open(out, "w"))
    print(meth, g, lf, np.round(r, 3), f"{time.time() - t:.0f}s", flush=True)
