"""TV-KAN v3 Feynman benchmark: run one or more shards of the job list on this machine.

One job = one method x one equation x one lambda multiplier x one seed. The job list is fixed and the same on every
machine, so shards can be spread over any computers (Kaggle, a desktop, a laptop) and merged afterwards.
Finished jobs are skipped, so a run cut short (e.g. Kaggle's 12-hour limit) is resumed by starting it again.

  python run_shard.py --shards 0,1 --of 24 --workers 4 --out results
  python run_shard.py --list --of 24          # how many jobs and estimated CPU-hours per shard
"""
import argparse, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ["tvs", "pyk", "bimt"]          # main benchmark
VARIANTS = ["tvsno", "pykocc"]           # 2x2 completion: TV-KAN without the Occam step, pykan with it
LAMF = ["0.3", "1", "3"]                     # multipliers on each method's default sparsity weight
SEEDS = range(20)
SEC = {"tvs": 480, "pyk": 310, "bimt": 240, "tvsno": 295, "pykocc": 430}  # mean seconds per run measured on the 3-seed pilot (2-core cloud VM)
TVS_ENV = dict(SAL="attr", TENS="raw", NMS="attr", PTHR="0.03", BAKE="1", ABLATE="2", ASTEPS="60", ATOL="0.03", TWOPHASE="1")


def equations():
    sys.path.insert(0, HERE)
    from feyn_tasks import FEYN
    return ["F_" + k for k in FEYN]


def jobs(methods=None, nseeds=None):
    J = [(m, t, l, s) for t in equations() for m in (methods or METHODS) for l in LAMF for s in (range(nseeds) if nseeds else SEEDS)]
    random.Random(2026).shuffle(J)           # fixed shuffle: every shard gets a similar mix of methods and equations
    return J


def done(path):
    """A run is finished when its result line AND its JSON, model and edge files exist (all written by the run)."""
    try:
        ok = any(line.startswith("F_") and "{" in line for line in open(path, encoding="utf-8"))
        if not ok or "Traceback" in open(path, encoding="utf-8").read(): return False
        b = os.path.basename(path)[:-4]; d = os.path.dirname(path)
        return all(os.path.exists(os.path.join(d, sub, b + ext)) for sub, ext in (("json", ".json"), ("models", ".pt"), ("edges", ".npz")))
    except FileNotFoundError:
        return False


def run(job, out):
    m, t, l, s = job
    path = os.path.join(out, f"{m}__{t}__lam{l}__s{s}.txt")
    if done(path):
        return job, "skip", 0
    env = dict(os.environ, PYTHONPATH=HERE, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WIDE="20",
               SEEDLIST=str(s), LAMF=l, JSON_OUT=os.path.abspath(os.path.join(out, "json", f"{m}__{t}__lam{l}__s{s}.json")),
               MODEL_OUT=os.path.abspath(os.path.join(out, "models", f"{m}__{t}__lam{l}__s{s}.pt")),
               EDGES_OUT=os.path.abspath(os.path.join(out, "edges", f"{m}__{t}__lam{l}__s{s}.npz")))
    if m == "tvs":
        env.update(TVS_ENV); cmd = [sys.executable, os.path.join(HERE, "tvs_run2.py"), "tvs", t]
    elif m == "tvsno":                                   # TV-KAN without the Occam step
        env.update(TVS_ENV); env["ABLATE"] = "0"; cmd = [sys.executable, os.path.join(HERE, "tvs_run2.py"), "tvs", t]
    elif m == "pykocc":                                  # pykan + the Occam step
        env["PYK_OCCAM"] = "1"; cmd = [sys.executable, os.path.join(HERE, "tvs_run2.py"), "pyk", t]
    elif m == "pyk":
        cmd = [sys.executable, os.path.join(HERE, "tvs_run2.py"), "pyk", t]
    else:
        cmd = [sys.executable, os.path.join(HERE, "tvs_baselines.py"), "bimt", t]
    t0 = time.time()
    with open(path + ".part", "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=out).returncode
    os.replace(path + ".part", path)
    return job, ("ok" if done(path) else f"FAILED rc={rc}"), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="0", help="comma-separated shard numbers to run on this machine, or 'all'")
    ap.add_argument("--of", type=int, default=24, help="total number of shards (the same on every machine)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel runs (= physical cores)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--seeds", type=int, default=20, help="seeds 0..N-1")
    ap.add_argument("--reverse", action="store_true", help="run the list from its end (to meet another machine in the middle)")
    ap.add_argument("--methods", default="tvs,pyk,bimt", help="comma-separated: tvs,pyk,bimt or the variants tvsno,pykocc")
    a = ap.parse_args()
    J = jobs(a.methods.split(","), a.seeds)
    if a.list:
        for k in range(a.of):
            sh = J[k::a.of]
            print(f"shard {k:2d}: {len(sh)} jobs, ~{sum(SEC[j[0]] for j in sh) / 3600:.1f} CPU-hours")
        print(f"total {len(J)} jobs, ~{sum(SEC[j[0]] for j in J) / 3600:.0f} CPU-hours")
        return
    for d in ("json", "models", "edges"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    ks = range(a.of) if a.shards == "all" else map(int, a.shards.split(","))
    mine = [j for k in ks for j in J[k::a.of]]
    mine.sort(key=lambda j: j[3])            # seeds 0,1,2,... first: at any moment the finished set is balanced over methods,
                                             # equations and lambdas, so partial results are already usable
    if a.reverse:
        mine.reverse()
    logf = open(os.path.join(a.out, "progress.log"), "a", encoding="utf-8")
    def say(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    say(f"{time.strftime('%Y-%m-%d %H:%M')} start: {len(mine)} jobs in shards {a.shards} of {a.of}, {a.workers} workers, output -> {os.path.abspath(a.out)}")
    n = 0; t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run, j, a.out) for j in mine]):
            job, status, sec = f.result(); n += 1
            say(f"[{n}/{len(mine)} {(time.time() - t0) / 3600:.1f}h] {' '.join(map(str, job))}: {status} {sec:.0f}s")


if __name__ == "__main__":
    main()
