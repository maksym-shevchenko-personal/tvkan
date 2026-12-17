"""Job runner for the X_* structure tasks and the Feynman grid extension (plan of 2026-12-11; harness only).

Queues (run in this order, each resumable; finished jobs are skipped):
  0  pilot: grid extension of 6 saved Feynman models; one seed-0 run of every new task x method (noise-free, lambda x1)
     plus the three Occam variants on X_shared, to time everything
  A  X_modules, X_shared                      without Occam (the two tasks to look at first)
  B  X_ring, X_link_c0.2, X_link_c0.5         without Occam; then X_weak: eps = 0 first, then eps = e0, 3 e0, 10 e0
                                              (e0 = smallest median test error among methods at eps = 0, noise-free)
  C  Occam variants on every task, at the lambda chosen in A-B, noise-free
  D  grid extension 5 -> 10 -> 20 -> 50 of all saved Feynman models (5 variants x 19 x 3 lambda x 10 seeds)

Methods: tvsno (TV-KAN v3 without Occam), v0 (same pipeline, VOTING=0), pyk (pykan), bimt (noise-free only);
Occam: tvs (TV-KAN v3), v0occ (VOTING=0 + Occam), pykocc (pykan + Occam). Lambda x0.3/1/3, v0 also x10/x30.
Noise sigma 0.03 per output (and noise-free); BIMT noise-free only. Seeds 0-9; jobs ordered seed by seed, so at any
moment the first k seeds hold complete paired comparisons.

Every job writes <name>.json (+ .pt, .txt; X_* jobs also .metrics.json) as soon as it ends; unfinished files end in
.part and are never fetched.

  python ext_shard.py --queues 0            pilot (then the VM stops; budget is re-estimated)
  python ext_shard.py --queues A,B,C,D      the rest
  python ext_shard.py --status              per task: complete seeds"""
import argparse, json, os, statistics as st, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("EXT_OUT", os.path.expanduser("~/ext"))
MODELS = os.environ.get("FEYN_MODELS", os.path.expanduser("~/rerun/feynman/models"))
TVS_ENV = dict(SAL="attr", TENS="raw", NMS="attr", PTHR="0.03", BAKE="1", ASTEPS="60", ATOL="0.03", TWOPHASE="1")
LAM = ["0.3", "1", "3"]; LAM_V0 = LAM + ["10", "30"]
NOISE = ["0", "0.03"]; SEEDS = range(10)
NOOCC = {"tvsno": LAM, "v0": LAM_V0, "pyk": LAM, "bimt": LAM}
OCC = {"tvs": "tvsno", "v0occ": "v0", "pykocc": "pyk"}             # Occam variant -> variant its lambda comes from
FEYN_KINDS = ["tvs", "tvsno", "pyk", "pykocc", "bimt"]


def log(msg):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ", time.gmtime()) + msg + "\n")


def name(m, t, l, n, s):
    return f"{m}__{t}__lam{l}__n{n}__s{s}"


def tdir(t):
    return os.path.join(OUT, "tasks" if t.startswith("X_") else "feynman", t)


def done(job):
    d = tdir(job["task"]); b = os.path.join(d, job["name"])
    need = [b + ".json"] + ([b + ".metrics.json", b + ".g10.json"] if job["kind"] == "train" else [])
    return all(os.path.exists(p) for p in need)


def train_job(m, t, l, n, s, eps_env=""):
    return dict(kind="train", method=m, task=t, lam=l, noise=n, seed=s, eps_env=eps_env, name=name(m, t, l, n, s))


def refine_job(k, t, l, s):
    return dict(kind="refine", method=k, task=t, lam=l, noise="0", seed=s, name=f"refine__{k}__{t}__lam{l}__s{s}")


def run_train(job):
    m, t, l, n, s = job["method"], job["task"], job["lam"], job["noise"], job["seed"]
    d = tdir(t); os.makedirs(d, exist_ok=True); b = os.path.join(d, job["name"])
    env = dict(os.environ, PYTHONPATH=HERE, PYTHONUTF8="1", THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               WIDE="20", SEEDLIST=str(s), LAMF=l, NOISE=n, X_WEAK_EPS=job["eps_env"],
               JSON_OUT=b + ".json.part", MODEL_OUT=b + ".pt.part", EDGES_OUT=b + ".npz")
    if m in ("tvsno", "v0", "tvs", "v0occ"):
        env.update(TVS_ENV); env["ABLATE"] = "2" if m in ("tvs", "v0occ") else "0"
        env["VOTING"] = "0" if m in ("v0", "v0occ") else "1"
        cmd = [sys.executable, os.path.join(HERE, "tvs_run2.py"), "tvs", t]
    elif m in ("pyk", "pykocc"):
        env["PYK_OCCAM"] = "1" if m == "pykocc" else "0"
        cmd = [sys.executable, os.path.join(HERE, "tvs_run2.py"), "pyk", t]
    else:
        cmd = [sys.executable, os.path.join(HERE, "tvs_baselines.py"), "bimt", t]
    wd = os.path.join(d, ".work_" + job["name"]); os.makedirs(wd, exist_ok=True)
    with open(b + ".txt.part", "w") as f:
        rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=wd).returncode
    for ext in (".txt", ".pt"):
        if os.path.exists(b + ext + ".part"): os.replace(b + ext + ".part", b + ext)
    if rc != 0 or not os.path.exists(b + ".json.part"):
        return f"FAILED rc={rc}"
    # metrics before the JSON is published, so a fetched JSON always has its metrics beside it
    mrc = subprocess.run([sys.executable, os.path.join(HERE, "struct_metrics.py"), b + ".metrics.json.part", b + ".pt", t, str(s)],
                         env=env, stdout=open(b + ".metrics.txt", "w"), stderr=subprocess.STDOUT, cwd=wd).returncode
    if mrc != 0 or not os.path.exists(b + ".metrics.json.part"):
        json.dump({"error": f"metrics rc={mrc}"}, open(b + ".metrics.json.part", "w"))
    os.replace(b + ".metrics.json.part", b + ".metrics.json")
    # grid extension 5 -> 10 of the same model, as Liu et al. (the graph is unchanged; accuracy at 10 intervals)
    renv = dict(env, EXT_LEVELS="5,10")
    rrc = subprocess.run([sys.executable, os.path.join(HERE, "ext_refine.py"), b + ".pt", t, str(s), m, b + ".g10.json.part"],
                         env=renv, stdout=open(b + ".g10.txt", "w"), stderr=subprocess.STDOUT, cwd=wd).returncode
    if not os.path.exists(b + ".g10.json.part"):
        json.dump({"error": f"refine rc={rrc}"}, open(b + ".g10.json.part", "w"))
    os.replace(b + ".g10.json.part", b + ".g10.json")
    os.replace(b + ".json.part", b + ".json")
    return "ok" if mrc == 0 and rrc == 0 else f"ok (metrics rc={mrc}, refine rc={rrc})"


def run_refine(job):
    k, t, l, s = job["method"], job["task"], job["lam"], job["seed"]
    d = tdir(t); os.makedirs(d, exist_ok=True); b = os.path.join(d, job["name"])
    src = os.path.join(MODELS, f"{k}__{t}__lam{l}__s{s}.pt")
    if not os.path.exists(src):
        json.dump({"task": t, "seed": s, "kind": k, "lamf": l, "missing model": True}, open(b + ".json", "w"))
        return "no model"
    env = dict(os.environ, PYTHONPATH=HERE, PYTHONUTF8="1", THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(b + ".txt", "w") as f:
        rc = subprocess.run([sys.executable, os.path.join(HERE, "ext_refine.py"), src, t, str(s), k, b + ".json.part"],
                            env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if os.path.exists(b + ".json.part"):
        os.replace(b + ".json.part", b + ".json"); return "ok"
    json.dump({"task": t, "seed": s, "kind": k, "lamf": l, "crashed": rc}, open(b + ".json", "w"))
    return f"FAILED rc={rc}"


def run_jobs(jobs, label, workers):
    todo = [j for j in jobs if not done(j)]
    log(f"{label}: {len(jobs)} jobs, {len(todo)} to run")
    t0 = time.time(); k = [0]
    def one(j):
        t = time.time()
        r = run_train(j) if j["kind"] == "train" else run_refine(j)
        k[0] += 1
        log(f"[{label} {k[0]}/{len(todo)} {(time.time() - t0) / 3600:.1f}h] {j['name']}: {r} {time.time() - t:.0f}s")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))            # map keeps submission order: seed by seed


def result(j):
    try:
        r = json.load(open(os.path.join(tdir(j["task"]), j["name"] + ".json")))
        return list(r.values())[0][0]
    except Exception:
        return None


def choose_lam(method, task, noise):
    """Lambda with the smallest median validation error over seeds (ties: larger lambda), as in the frozen protocol."""
    by = {}
    for l in NOOCC[method]:
        v = [r["val RMSE"] for s in SEEDS if (r := result(train_job(method, task, l, noise, s)))]
        if v: by[l] = st.median(v)
    return min(by, key=lambda l: (by[l], -float(l))) if by else "1"


def seed_major(tasks, methods, noises=NOISE, eps_env=""):
    J = []
    for s in SEEDS:
        for t in tasks:
            for m, lams in methods.items():
                for n in (["0"] if m == "bimt" else noises):
                    for l in lams:
                        J.append(train_job(m, t, l, n, s, eps_env))
    return J


WEAK_EPS_FILE = lambda: os.path.join(OUT, "weak_eps.txt")


def weak_tasks():
    from new_tasks import weak_name
    eps = open(WEAK_EPS_FILE()).read().strip().split(",") if os.path.exists(WEAK_EPS_FILE()) else []
    return eps, [weak_name(float(e)) for e in eps]


def queue_0(w):
    J = [refine_job(k, t, l, 0) for k, t, l in [("tvs", "F_I.30.3", "3"), ("pyk", "F_I.30.3", "0.3"), ("bimt", "F_I.30.3", "1"),
                                              ("tvs", "F_II.38.3", "1"), ("pyk", "F_II.38.3", "1"), ("bimt", "F_II.38.3", "1")]]
    for t in ["X_shared", "X_ring", "X_modules", "X_link_c0.5", "X_weak_e0.00000"]:
        for m in ["tvsno", "v0", "pyk", "bimt"]:
            J.append(train_job(m, t, "1", "0", 0))
    for m in OCC:
        J.append(train_job(m, "X_shared", "1", "0", 0))
    run_jobs(J, "Q0", w)


def queue_A(w):
    run_jobs(seed_major(["X_modules", "X_shared"], NOOCC), "QA", w)


def queue_B(w):
    run_jobs(seed_major(["X_ring", "X_link_c0.2", "X_link_c0.5"], NOOCC), "QB ring/link", w)
    lam_n = {(m, n): choose_lam(m, "X_modules", n) for m in ("tvsno", "v0", "pyk") for n in NOISE}
    log(f"X_weak lambda (from X_modules): {lam_n}")
    w0 = "X_weak_e0.00000"
    J = [train_job(m, w0, lam_n[(m, n)], n, s) for s in SEEDS for m in ("tvsno", "v0", "pyk") for n in NOISE]
    run_jobs(J, "QB weak eps=0", w)
    if not os.path.exists(WEAK_EPS_FILE()):
        meds = {m: st.median([r["rel. RMSE"] for s in SEEDS if (r := result(train_job(m, w0, lam_n[(m, '0')], "0", s)))])
                for m in ("tvsno", "v0", "pyk")}
        e0 = min(meds.values())                                     # f0 has std 1: relative error = absolute error
        eps = [round(e0 * k, 5) for k in (1, 3, 10)]
        open(WEAK_EPS_FILE(), "w").write(",".join(f"{e:.5f}" for e in eps))
        log(f"X_weak e0 = {e0:.5f} (medians {meds}); eps = {eps}")
    eps, names = weak_tasks()
    env = ",".join(eps)
    J = [train_job(m, t, lam_n[(m, n)], n, s, env) for s in SEEDS for t in names for m in ("tvsno", "v0", "pyk") for n in NOISE]
    run_jobs(J, "QB weak", w)


def queue_C(w):
    eps, names = weak_tasks(); env = ",".join(eps)
    J = []
    for s in SEEDS:
        for t in ["X_shared", "X_ring", "X_modules", "X_link_c0.2", "X_link_c0.5", "X_weak_e0.00000"] + names:
            src = "X_modules" if t.startswith("X_weak") else t
            for m, base in OCC.items():
                J.append(train_job(m, t, choose_lam(base, src, "0"), "0", s, env))
    run_jobs(J, "QC", w)


def queue_D(w):
    sys.path.insert(0, HERE)
    from feyn_tasks import FEYN
    J = [refine_job(k, "F_" + f, l, s) for s in SEEDS for f in FEYN for k in FEYN_KINDS for l in LAM]
    run_jobs(J, "QD", w)


def status():
    if not os.path.isdir(OUT):
        print("no results yet"); return
    for root in ("tasks", "feynman"):
        p = os.path.join(OUT, root)
        if not os.path.isdir(p): continue
        for t in sorted(os.listdir(p)):
            files = [f for f in os.listdir(os.path.join(p, t)) if f.endswith(".json") and not f.endswith((".metrics.json", ".g10.json"))]
            seeds = {}
            for f in files:
                s = int(f.rsplit("__s", 1)[1].split(".")[0]); seeds[s] = seeds.get(s, 0) + 1
            print(f"{t:22s} runs {len(files):4d}   per seed: " + " ".join(f"s{s}:{seeds[s]}" for s in sorted(seeds)))
    for f in sorted(os.listdir(OUT)):
        if f.startswith("DONE_"): print(f)


def summary(only=None):
    """Per task, method, noise and lambda: seeds done, median relative test error and the share of runs passing the
    task's structure checks (from the .metrics.json files)."""
    p = os.path.join(OUT, "tasks")
    if not os.path.isdir(p):
        print("no X_* results yet"); return
    for t in sorted(os.listdir(p)):
        if only and t != only: continue
        rows = {}
        for f in os.listdir(os.path.join(p, t)):
            if not f.endswith(".metrics.json"): continue
            b = f[:-len(".metrics.json")]
            try:
                r = list(json.load(open(os.path.join(p, t, b + ".json"))).values())[0][0]
                mt = json.load(open(os.path.join(p, t, f)))
            except Exception:
                continue
            try:
                mt["_g10"] = json.load(open(os.path.join(p, t, b + ".g10.json")))["levels"]["10"]["rel. RMSE"]
            except Exception:
                mt["_g10"] = None
            m, _, l, n, _ = b.split("__")
            rows.setdefault((m, n[1:], l[3:]), []).append((r, mt))
        print(f"== {t}")
        for (m, n, l), v in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0], float(kv[0][2]))):
            err = st.median(r["rel. RMSE"] for r, _ in v); E = [mt for _, mt in v]
            g10 = [e["_g10"] for e in E if e.get("_g10") is not None]
            frac = lambda key: f"{sum(bool(e.get(key)) for e in E)}/{len(E)}"
            act = lambda want: f"{sum(e.get('active inputs') == want for e in E)}/{len(E)}"
            edges = st.median(r.get("active edges", 0) for r, _ in v)
            e10 = f"{st.median(g10):.4f}" if g10 else "  -   "
            line = f"  {m:7s} noise {n:5s} lam x{l:4s} seeds {len(v):2d}  rel err G5 {err:.4f} G10 {e10}  edges {edges:5.1f}"
            if t == "X_modules":
                line += f"  inputs x1..x6 exactly {act([0, 1, 2, 3, 4, 5])}  cross coupling {frac('spurious cross coupling')}"
            elif t.startswith("X_link"):
                line += f"  link found {frac('link found')}"
            elif t == "X_shared":
                nodes = st.median(e.get("nodes serving all outputs", {}).get("0.1", 0) for e in E)
                line += (f"  branches pure {frac('branches pure')}  h in one node {frac('h in one node')}"
                         f"  h in layer 1 {frac('h in layer 1')}  shared nodes (0.1) {nodes}")
            elif t == "X_ring":
                line += f"  true pairs in top 8 (median) {st.median(e.get('true pairs in top 8', 0) for e in E)}  all 8 inputs {act(list(range(8)))}"
            elif t.startswith("X_weak"):
                line += f"  found {frac('found')}" if not t.endswith("e0.00000") else f"  false x9 {frac('false find')}"
            print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queues", default="")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--summary", nargs="?", const="", default=None, help="results so far (optionally one task)")
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    if a.status:
        status(); return
    if a.summary is not None:
        summary(a.summary or None); return
    for q in [q for q in a.queues.split(",") if q]:
        if os.path.exists(os.path.join(OUT, f"DONE_{q}")): continue
        {"0": queue_0, "A": queue_A, "B": queue_B, "C": queue_C, "D": queue_D}[q](a.workers)
        open(os.path.join(OUT, f"DONE_{q}"), "w").write(time.strftime("%F %T", time.gmtime()))
        log(f"queue {q} done")


if __name__ == "__main__":
    main()
