"""Merge Feynman benchmark results from all machines and pick lambda by VALIDATION error (test set untouched).

  python merge_results.py results_kaggle1 results_i7 results_laptop ...
  SEEDS=5 python merge_results.py results      # only seeds 0..4 (a balanced partial cut)

Protocol (fixed before the runs):
  * per method and equation, lambda = the multiplier whose median validation RMSE over seeds is lowest
    (ties -> the larger multiplier, i.e. the sparser model);
  * with that lambda, report on the TEST set: share of seeds with absolute RMSE < 1e-2 (Liu's criterion), median abs RMSE,
    and the smallest network (edges) among those seeds; also the median edges over seeds (robustness).
"""
import ast, glob, os, re, statistics as st, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tvs_run import TASKS, data
from feyn_tasks import FEYN

pat = re.compile(r"^(F_\S+) (TVS-KAN|bimt|pykan) (\d+) (\{.*\})\s*$", re.M)
key = {"TVS-KAN": "tvs", "pykan": "pyk", "bimt": "bimt"}
R = defaultdict(lambda: defaultdict(dict))            # R[(method, task)][lamf][seed] = result dict
for d in sys.argv[1:] or ["results"]:
    for f in glob.glob(os.path.join(d, "*__*__lam*__s*.txt")):
        lamf = re.search(r"__lam([0-9.]+)__s", f).group(1)
        txt = open(f, encoding="utf-8").read()
        if not pat.search(txt.replace("\r", "\n")) and "Error" in txt:      # the run crashed: count it as not solved
            mk, task, seed = re.match(r"(\w+?)__(F_\S+?)__lam[0-9.]+__s(\d+)\.txt", os.path.basename(f)).groups()
            if int(seed) < int(os.environ.get("SEEDS", 10 ** 9)):
                R[(mk, task)][lamf][int(seed)] = {"rel. RMSE": float("inf"), "val RMSE": float("inf"), "active edges": float("nan"),
                                                  "active nodes per layer": [], "sec": float("nan"), "failed": True}
            continue
        for ln in open(f, encoding="utf-8"):
            m = pat.match(ln.strip())
            if m:
                if int(m.group(3)) < int(os.environ.get("SEEDS", 10 ** 9)):
                    R[(key[m.group(2)], m.group(1))][lamf][int(m.group(3))] = ast.literal_eval(m.group(4))

meths = [("tvs", "TV-KAN"), ("pyk", "pykan"), ("bimt", "BIMT")]
n_jobs = sum(len(s) for v in R.values() for s in v.values())
print(f"{n_jobs} finished runs read" + (f" (seeds < {os.environ['SEEDS']})" if os.environ.get("SEEDS") else "") + "\n")
print(f"{'eq':10s} {'Liu':9s} " + " ".join(f"{lab + ': lam / solved / med abs / best (edges) / med edges':58s}" for _, lab in meths))
tot = {lab: dict(solved=0, seeds_ok=0, seeds=0, fewest=0, le_liu=0, edges=[], err=[], sec=[], sec_all=[]) for _, lab in meths}
for name in FEYN:
    t = "F_" + name; sd = float(data(t, 2000, 2)[1].std()); liu = TASKS[t][3]
    le = sum(a * b for a, b in zip(liu[:-1], liu[1:]))
    row = f"{name:10s} {str(liu).replace(' ', ''):9s} "; best_e = {}
    for mk, lab in meths:
        byl = R.get((mk, t), {})
        if not byl:
            row += f"{'-':58s} "; continue
        lam = min(byl, key=lambda l: (st.median(r["val RMSE"] for r in byl[l].values()), -float(l)))
        runs = list(byl[lam].values())
        ok = [r for r in runs if r["rel. RMSE"] * sd < 1e-2]
        med = st.median(r["rel. RMSE"] * sd for r in runs)
        mede = st.median([r["active edges"] for r in runs if not r.get("failed")] or [float("nan")])
        T_fail = sum(1 for r in runs if r.get("failed")); tot[lab].setdefault("failed", 0); tot[lab]["failed"] += T_fail
        b = min(ok, key=lambda r: (r["active edges"], r["rel. RMSE"])) if ok else None
        T = tot[lab]; T["seeds_ok"] += len(ok); T["seeds"] += len(runs); T["err"].append(med); T["edges"].append(mede)
        T["sec"] += [r["sec"] for r in runs if not r.get("failed")]
        T["sec_all"] += [r["sec"] for l in byl for r in byl[l].values() if not r.get("failed")]
        if b:
            T["solved"] += 1; best_e[lab] = b["active edges"]
            n = b["active nodes per layer"]; ec = b["active edges"] - (1 if n[-2] == 1 else 0)
            T["le_liu"] += ec <= le
        cell = f"x{lam} / {len(ok)}/{len(runs)} / {med:.1e} / " + (f"{b['active edges']} {n}".replace(" ", "") if b else "none") + f" / {mede:g}"
        row += f"{cell:58s} "
    if best_e:
        m = min(best_e.values())
        for lab, e in best_e.items():
            tot[lab]["fewest"] += e == m
    print(row)
print()
for lab, T in tot.items():
    if T["seeds"]:
        print(f"{lab:7s} solved {T['solved']}/{len(FEYN)} equations; seeds below 1e-2: {T['seeds_ok']}/{T['seeds']}; "
              f"fewest edges of the three: {T['fewest']}; not larger than Liu's shape: {T['le_liu']}; "
              f"median over equations: abs RMSE {st.median(T['err']):.1e}, edges {st.median(T['edges']):g}"
              + (f"; crashed runs at the chosen lambda: {T['failed']}" if T.get("failed") else ""))
print("\nprice tag  (A = training: mean s per run on this machine, and total for the whole lambda grid per equation and seed;"
      "  B = inference: median active edges, ~50 FLOP each; dense [2,20,10,1] = 250 edges)")
for lab, T in tot.items():
    if T["seeds"]:
        E = st.median(T["edges"]); nl = len(T["sec_all"]) / max(1, len(T["sec"]))
        print(f"{lab:7s} A: {st.mean(T['sec']):5.0f} s/run, x{nl:.0f} lambdas -> {st.mean(T['sec']) * nl:5.0f} s   "
              f"B: {E:g} edges ~{E * 50:.0f} FLOP, {250 / E:.0f}x smaller than dense")
