"""Table 6 (voting-off ablation): six variants at sparsity weight x1, 5 grid intervals, 19 Feynman formulas x seeds.

Reads the result lines of the rerun (tvs, tvsno, pyk, pykocc) and of the ablation runs (v0occ, v0; abl_shard.py).
A run without a result line (a crash) counts as not solved. Solved = absolute test RMSE < 1e-2, absolute = relative
RMSE x standard deviation of the test targets, as in analyze_tables.py.

  python ablation_table.py RERUN_RUNS_DIR ABLATION_DIR [n_seeds=10]
"""
import ast, math, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tvs_run import data
from feyn_tasks import FEYN

PAT = re.compile(r"^(F_\S+) (TVS-KAN|bimt|pykan) (\d+) (\{.*\})\s*$", re.M)
VARIANTS = [("Voting + Occam (TV-KAN)", "tvs"), ("Voting, no Occam", "tvsno"), ("No voting, Occam", "v0occ"),
            ("No voting, no Occam", "v0"), ("pykan", "pyk"), ("pykan + our Occam step", "pykocc")]


def mcnemar(a, b):
    x = sum(p and not q for p, q in zip(a, b)); y = sum(q and not p for p, q in zip(a, b)); n = x + y
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return x, y, p


def main():
    rerun, abl = sys.argv[1], sys.argv[2]; nseeds = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    sd = {"F_" + k: float(data("F_" + k, 2000, 2)[1].std()) for k in FEYN}
    pairs = [("F_" + k, s) for k in FEYN for s in range(nseeds)]

    def get(kind, task, seed):
        p = os.path.join(abl if kind.startswith("v0") else rerun, f"{kind}__{task}__lam1__s{seed}.txt")
        m = PAT.search(open(p, encoding="utf-8").read()) if os.path.exists(p) else None
        return ast.literal_eval(m.group(4)) if m else None

    R, S = {}, {}
    print(f"{len(pairs)} paired runs (19 formulas x {nseeds} seeds), sparsity weight x1, 5 grid intervals")
    for name, k in VARIANTS:
        rows = [(get(k, t, s), t) for t, s in pairs]
        ok = [r is not None and r["rel. RMSE"] * sd[t] < 1e-2 for r, t in rows]; R[k] = ok
        g = [(r, t) for r, t in rows if r is not None]
        print(f"  {name:26s} solved {sum(ok):3d}  crashed {len(rows) - len(g)}  median abs RMSE {st.median(r['rel. RMSE'] * sd[t] for r, t in g):.1e}"
              f"  mean edges {st.mean(r['active edges'] for r, _ in g):.1f}  training {st.mean(r['sec'] for r, _ in g):.0f} s")
        S[k] = [r["active edges"] if r else None for r, _ in rows]
    print("McNemar (a only : b only, exact two-sided p):")
    for a, b in [("tvsno", "v0"), ("tvs", "v0occ"), ("v0occ", "v0"), ("tvs", "tvsno"), ("v0", "pyk"), ("v0occ", "pykocc"), ("tvs", "pykocc"), ("tvsno", "pyk")]:
        x, y, p = mcnemar(R[a], R[b]); print(f"  {a} vs {b}: {x} : {y}  p = {p:.3g}")
    sm = sum(a is not None and b is not None and a < b for a, b in zip(S["tvsno"], S["v0"]))
    lg = sum(a is not None and b is not None and a > b for a, b in zip(S["tvsno"], S["v0"]))
    print(f"edges, voting vs no voting (no Occam): smaller in {sm}, larger in {lg} of {len(pairs)} pairs")


if __name__ == "__main__":
    main()
