"""Exploratory screening of the voting knobs on the five X_* tasks (plan of 2026-12-14; harness only, tvs_kan.py frozen v3).

TV-KAN v3 without the Occam step (the tvsno settings of ext_shard.py: TVS_ENV, WIDE=20, lambda x1), noise-free,
seeds 0-2 (data seed = model seed, as in ext_shard), no grid extension. Variants, each on both spline grids:
  grid  tanh  = v3 (tanh-squashed training grid, projected to the data range after training: TWOPHASE=1)
        range = data-range grid from the start (SQUASH=range, TWOPHASE=0, range updates in the first 80 steps)
  knob  base  = v3 schedule;  m1 = stick sharpness max 3 -> 1 (TV_MMAX);  q2 = NMS exponent max 4 -> 2 (TV_QMAX);
        r05 = NMS radius 1 -> 0.5 (TV_NMSR);  s2 = final sigma 1 -> 2 (TV_SIGMA_END)
One <name>.json + .metrics.json + .pt per run, written atomically; finished runs are skipped on restart.

  python screen.py OUT [--workers 4]      run (resumable)
  python screen.py OUT --status           progress and time estimate"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TVS_ENV = dict(SAL="attr", TENS="raw", NMS="attr", PTHR="0.03", BAKE="1", ASTEPS="60", ATOL="0.03", TWOPHASE="1",
               ABLATE="0", VOTING="1", WIDE="20", LAMF="1", NOISE="0")
GRIDS = {"tanh": {}, "range": {"SQUASH": "range", "TWOPHASE": "0"}}
KNOBS = {"base": {}, "m1": {"TV_MMAX": "1"}, "q2": {"TV_QMAX": "2"}, "r05": {"TV_NMSR": "0.5"}, "s2": {"TV_SIGMA_END": "2"}}
TASKS = ["X_shared", "X_ring", "X_link_c0.2", "X_link_c0.5", "X_modules"]
SEEDS = [0, 1, 2]


def jobs():
    return [(g, k, t, s) for s in SEEDS for t in TASKS for g in GRIDS for k in KNOBS]


def name(g, k, t, s):
    return f"{g}__{k}__{t}__s{s}"


def done(out, j):
    b = os.path.join(out, name(*j))
    return os.path.exists(b + ".json") and os.path.exists(b + ".metrics.json")


def log(out, msg):
    with open(os.path.join(out, "progress.log"), "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ", time.gmtime()) + msg + "\n")


def run(out, j):
    g, k, t, s = j; b = os.path.join(out, name(*j)); t0 = time.time()
    env = dict(os.environ, PYTHONPATH=HERE, PYTHONUTF8="1", THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               SEEDLIST=str(s), JSON_OUT=b + ".json.part", MODEL_OUT=b + ".pt.part")
    env.update(TVS_ENV); env.update(GRIDS[g]); env.update(KNOBS[k])        # later entries override (range: TWOPHASE=0)
    wd = os.path.join(out, ".work_" + name(*j)); os.makedirs(wd, exist_ok=True)
    with open(b + ".txt", "w") as f:
        rc = subprocess.run([sys.executable, os.path.join(HERE, "tvs_run2.py"), "tvs", t], env=env, stdout=f,
                            stderr=subprocess.STDOUT, cwd=wd).returncode
    if rc != 0 or not os.path.exists(b + ".json.part"):
        return f"FAILED rc={rc}"
    os.replace(b + ".pt.part", b + ".pt")
    mrc = subprocess.run([sys.executable, os.path.join(HERE, "struct_metrics.py"), b + ".metrics.json.part", b + ".pt", t, str(s)],
                         env=env, stdout=open(b + ".metrics.txt", "w"), stderr=subprocess.STDOUT, cwd=wd).returncode
    if mrc != 0 or not os.path.exists(b + ".metrics.json.part"):
        json.dump({"error": f"metrics rc={mrc}"}, open(b + ".metrics.json.part", "w"))
    os.replace(b + ".metrics.json.part", b + ".metrics.json")
    os.replace(b + ".json.part", b + ".json")
    return f"ok {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--status", action="store_true"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); J = jobs(); todo = [j for j in J if not done(a.out, j)]
    if a.status:
        secs = [float(l.split(" ok ")[1].rstrip("s\n")) for l in open(os.path.join(a.out, "progress.log")) if " ok " in l] \
            if os.path.exists(os.path.join(a.out, "progress.log")) else []
        per = sum(secs) / len(secs) if secs else float("nan")
        print(f"{len(J) - len(todo)}/{len(J)} done; mean {per:.0f} s per run; about {len(todo) * per / a.workers / 3600:.1f} h left on {a.workers} workers")
        return
    log(a.out, f"start: {len(todo)} of {len(J)} runs to do, {a.workers} workers")
    n = [len(J) - len(todo)]
    def one(j):
        r = run(a.out, j); n[0] += 1; log(a.out, f"[{n[0]}/{len(J)}] {name(*j)}: {r}"); return r
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    log(a.out, "finished")


if __name__ == "__main__":
    main()
