"""Feynman held-out benchmark: all tables of the paper from the per-run result files.
python analyze.py RESULTS_DIR  ->  prints the tables and writes summary.json
Groups: main (tvs, pyk, bimt; seeds 0-9) and 2x2 (tvs, tvsno, pyk, pykocc, + bimt; seeds 0-4).
Lambda per (method, formula) = lowest median VALIDATION RMSE over the group's seeds (ties -> larger multiplier)."""
import ast, glob, json, math, os, re, statistics as st, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tvs_run import TASKS, data
from feyn_tasks import FEYN

D = sys.argv[1] if len(sys.argv) > 1 else "results"
pat = re.compile(r"^(F_\S+) (TVS-KAN|bimt|pykan) (\d+) (\{.*\})\s*$", re.M)
R = defaultdict(lambda: defaultdict(dict))          # R[(mk, task)][lam][seed]
for f in glob.glob(os.path.join(D, "*__F_*__lam*__s*.txt")):
    mk, task, lam, seed = re.match(r"(\w+?)__(F_\S+?)__lam([0-9.]+)__s(\d+)\.txt", os.path.basename(f)).groups()
    txt = open(f, encoding="utf-8").read().replace("\r", "\n"); m = pat.search(txt)
    if m: R[(mk, task)][lam][int(seed)] = ast.literal_eval(m.group(4))
    elif "Error" in txt:
        R[(mk, task)][lam][int(seed)] = {"rel. RMSE": math.inf, "val RMSE": math.inf, "active edges": math.nan,
                                         "active nodes per layer": [], "per-output inputs": None, "sec": math.nan, "failed": True}
SD = {("F_" + n): float(data("F_" + n, 2000, 2)[1].std()) for n in FEYN}
SEP = ["I.15.3x", "I.16.6", "I.27.6", "I.30.5", "II.11.27", "II.35.18", "II.38.3", "III.10.19"]
LABEL = {"tvs": "TV-KAN", "tvsno": "TV-KAN without Occam", "pyk": "pykan", "pykocc": "pykan + Occam", "bimt": "BIMT-KAN"}


def select(mk, t, ns):
    byl = {l: {s: r for s, r in v.items() if s < ns} for l, v in R[(mk, t)].items()}
    byl = {l: v for l, v in byl.items() if v}
    lam = min(byl, key=lambda l: (st.median(r["val RMSE"] for r in byl[l].values()), -float(l)))
    return lam, byl[lam], byl


def graph(r):
    return (tuple(r["active nodes per layer"]), r["active edges"], str(r.get("per-output inputs")))


def group(methods, ns, ref_methods):
    out = {"seeds": ns, "methods": {}}; per = {}
    for mk in methods:
        T = defaultdict(list); T.update(solved=0, runs_ok=0, runs=0, failed=0, fewest=0, le_liu=0, exact=0, exact_n=0, agree=0,
                                        common=0)
        per[mk] = {}
        for n in FEYN:
            t = "F_" + n; sd = SD[t]; liu = TASKS[t][3]; le = sum(a * b for a, b in zip(liu[:-1], liu[1:]))
            lam, runs, byl = select(mk, t, ns); rl = [runs[s] for s in sorted(runs)]
            ok = [r for r in rl if r["rel. RMSE"] * sd < 1e-2]
            med = st.median(r["rel. RMSE"] * sd for r in rl)
            good = [r for r in rl if not r.get("failed")]
            mede = st.median([r["active edges"] for r in good]) if good else math.nan
            b = min(ok, key=lambda r: (r["active edges"], r["rel. RMSE"])) if ok else None
            T["runs"] += len(rl); T["runs_ok"] += len(ok); T["failed"] += sum(r.get("failed", False) for r in rl)
            T["err"].append(med); T["edges"].append(mede); T["sec"] += [r["sec"] for r in good]
            T["sec_grid"] += [r["sec"] for l in byl for r in byl[l].values() if not r.get("failed")]
            if b:
                T["solved"] += 1; nds = b["active nodes per layer"]; ec = b["active edges"] - (1 if nds[-2] == 1 else 0)
                T["le_liu"] += ec <= le
            if n in SEP:
                T["exact_n"] += len(rl)
                T["exact"] += sum(r["rel. RMSE"] * sd < 1e-2 and r["active nodes per layer"] == [2, 1, 1, 1] and r["active edges"] == 4 for r in rl)
            sol = [r["rel. RMSE"] * sd < 1e-2 for r in rl]; T["agree"] += all(sol) or not any(sol)
            T["common"] += Counter(graph(r) for r in good).most_common(1)[0][1] if good else 0
            ee = [r["active edges"] for r in good]; T["erange"].append(max(ee) - min(ee) if ee else math.nan)
            per[mk][n] = dict(lam=lam, solved=len(ok), n=len(rl), best=b["active edges"] if b else None,
                              best_nodes=b["active nodes per layer"] if b else None, med_err=med, med_edges=mede,
                              by_seed={s: (runs[s]["rel. RMSE"] * sd < 1e-2, runs[s]["active edges"]) for s in runs})
        # per-seed spreads
        seeds = sorted({s for n in FEYN for s in per[mk][n]["by_seed"]})
        fs = [sum(per[mk][n]["by_seed"].get(s, (False, 0))[0] for n in FEYN) for s in seeds]
        me = [st.mean([per[mk][n]["by_seed"][s][1] for n in FEYN if per[mk][n]["by_seed"].get(s, (False,))[0]] or [math.nan]) for s in seeds]
        T["solved_per_seed"] = (min(fs), max(fs)); T["edges_per_seed"] = (min(me), max(me))
        out["methods"][mk] = T
    for n in FEYN:                                       # fewest edges among the reference methods
        be = {mk: per[mk][n]["best"] for mk in ref_methods if per[mk][n]["best"] is not None}
        if be:
            m = min(be.values())
            for mk, e in be.items(): out["methods"][mk]["fewest"] += e == m
    out["per"] = per
    return out


def mcnemar(per, a, b):
    """Paired over (formula, seed) at each method's selected lambda: solved by a only vs by b only; exact two-sided test."""
    x = y = 0
    for n in FEYN:
        for s, (sa, _) in per[a][n]["by_seed"].items():
            sb = per[b][n]["by_seed"].get(s, (None,))[0]
            if sb is None: continue
            x += sa and not sb; y += sb and not sa
    k, N = min(x, y), x + y
    p = min(1.0, 2 * sum(math.comb(N, i) for i in range(k + 1)) / 2 ** N) if N else 1.0
    return x, y, p


def show(G, title, ref):
    print(f"\n=== {title}: {G['seeds']} seeds ===")
    for mk, T in G["methods"].items():
        print(f"{LABEL[mk]:22s} formulas {T['solved']}/19  runs {T['runs_ok']}/{T['runs']}  fewest(of {'/'.join(ref)}) {T['fewest'] if mk in ref else '-'}"
              f"  <=Liu {T['le_liu']}  med edges {st.median(T['edges']):g}  med abs RMSE {st.median(T['err']):.1e}"
              f"  exact {T['exact']}/{T['exact_n']}  agree {T['agree']}/19  common graph {T['common']}/{T['runs']}"
              f"  edge range med/max {st.median(T['erange']):g}/{max(T['erange']):g}  solved/seed {T['solved_per_seed']}"
              f"  edges/seed {tuple(round(v, 1) for v in T['edges_per_seed'])}  crashed {T['failed']}  sec/run {st.mean(T['sec']):.0f}")


if __name__ == "__main__":
    A = group(["tvs", "pyk", "bimt"], 10, ["tvs", "pyk", "bimt"]); show(A, "main", ["tvs", "pyk", "bimt"])
    B = group(["tvs", "tvsno", "pyk", "pykocc", "bimt"], 5, ["tvs", "tvsno", "pyk", "pykocc", "bimt"]); show(B, "2x2", ["tvs", "tvsno", "pyk", "pykocc", "bimt"])
    print("\nMcNemar, 2x2 at 5 seeds (a only : b only, p):")
    for a, b in [("tvs", "tvsno"), ("tvs", "pykocc"), ("tvsno", "pyk"), ("pykocc", "pyk"), ("tvs", "pyk"), ("tvsno", "pykocc")]:
        print(f"  {LABEL[a]} vs {LABEL[b]}: {mcnemar(B['per'], a, b)}")
    print("McNemar, main at 10 seeds:")
    for a, b in [("tvs", "pyk"), ("tvs", "bimt")]:
        print(f"  {LABEL[a]} vs {LABEL[b]}: {mcnemar(A['per'], a, b)}")
    json.dump({"main": A, "2x2": B}, open("summary.json", "w"), default=lambda o: list(o) if isinstance(o, tuple) else str(o), indent=1)
