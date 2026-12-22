"""Voting-off ablation (Table 6) on the single machine type of the rerun: TV-KAN with all votes fixed to 1 (VOTING=0),
with and without the Occam step, at sparsity weight x1, seeds 0-9, on the 19 Feynman formulas (380 runs).
Everything else is the frozen v3 pipeline and harness, exactly as for the rerun's "tvs" (v0occ) and "tvsno" (v0)
runs; result line, JSON, model and edge files are written in the rerun's layout, so analyze_tables-style scripts read
them unchanged. Finished runs are skipped, so a cut-short run is resumed by starting it again.

  python abl_shard.py --workers 8 --out results
"""
import argparse, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_shard import TVS_ENV, done, equations

VARIANTS = {"v0occ": "2", "v0": "0"}      # ABLATE=2: Occam step on; ABLATE=0: off
LAMF, SEEDS = "1", range(10)


def run(job, out):
    m, t, s = job
    b = f"{m}__{t}__lam{LAMF}__s{s}"; path = os.path.join(out, b + ".txt")
    if done(path):
        return job, "skip", 0
    env = dict(os.environ, PYTHONPATH=HERE, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", WIDE="20", SEEDLIST=str(s), LAMF=LAMF, VOTING="0",
               JSON_OUT=os.path.abspath(os.path.join(out, "json", b + ".json")),
               MODEL_OUT=os.path.abspath(os.path.join(out, "models", b + ".pt")),
               EDGES_OUT=os.path.abspath(os.path.join(out, "edges", b + ".npz")))
    env.update(TVS_ENV); env["ABLATE"] = VARIANTS[m]
    t0 = time.time()
    with open(path + ".part", "w", encoding="utf-8") as f:
        rc = subprocess.run([sys.executable, os.path.join(HERE, "tvs_run2.py"), "tvs", t], env=env,
                            stdout=f, stderr=subprocess.STDOUT, cwd=out).returncode
    os.replace(path + ".part", path)
    return job, ("ok" if done(path) else f"FAILED rc={rc}"), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    for sub in ("json", "models", "edges"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    J = [(m, t, s) for t in equations() for m in VARIANTS for s in SEEDS]
    random.Random(2026).shuffle(J)
    n = 0
    with ThreadPoolExecutor(a.workers) as ex, open(os.path.join(a.out, "progress.log"), "a") as log:
        for fut in as_completed([ex.submit(run, j, a.out) for j in J]):
            job, st, sec = fut.result(); n += 1
            log.write(f"{time.strftime('%F %T')} {n}/{len(J)} {job} {st} {sec:.0f}s\n"); log.flush()


if __name__ == "__main__":
    main()
