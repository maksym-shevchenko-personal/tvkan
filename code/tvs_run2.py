"""Equal conditions: both methods train with full-batch L-BFGS (200 steps), then prune, then refit 100 steps.
TVS-KAN: tensor annealing during the 200 steps, node tensors re-accumulated every 5 steps."""
import json, sys, time, math, os
os.makedirs("model", exist_ok=True)
import torch
from tvs_kan import TVSKAN
WIDE = int(os.environ.get("WIDE", 5)); NOISE = float(os.environ.get("NOISE", 0)); SQUASH = os.environ.get("SQUASH", "tanh"); RUPD = int(os.environ.get("RANGE_UPD", 80)); DELAY = int(os.environ.get("ANNEAL_DELAY", 0)); LAMF = float(os.environ.get("LAMF", 1.0))   # multiplier on each method's default sparsity weight (lambda grid)
TWOPHASE = int(os.environ.get("TWOPHASE", 0)); SAL = os.environ.get("SAL", "layer"); PTHR = float(os.environ.get("PTHR", 0.05)); MERGE = int(os.environ.get("MERGE", 0)); ABLATE = int(os.environ.get("ABLATE", 0)); BAKE = int(os.environ.get("BAKE", 0)); ASTEPS = int(os.environ.get("ASTEPS", 30)); ATOL = float(os.environ.get("ATOL", 0.003))


def noisy(y, seed=11):
    g = torch.Generator().manual_seed(seed)
    if y.dim() == 2 and y.shape[1] > 1:          # several outputs: noise scaled by each output's own std
        return y + NOISE * y.std(0, keepdim=True) * torch.randn(y.shape, generator=g)
    return y + NOISE * y.std() * torch.randn(y.shape, generator=g)


def dseeds(task, seed):
    """Data seeds (train, test, validation, noise). Synthetic X_* tasks draw their own data per model seed, so the
    spread over seeds includes the data; every other task keeps the fixed data of the frozen protocol."""
    if task.startswith("X_"):
        b = 1000 + 10 * seed
        return b + 1, b + 2, b + 3, 11 + 1000 + seed
    return 1, 2, 3, 11


def relerr(m, x, y):
    """Relative test/validation error. One output: RMSE / std (as in the frozen protocol). Several outputs: the mean
    over outputs of MSE_k / var(y_k), square-rooted, so a large-scale output does not dominate."""
    with torch.no_grad():
        if y.shape[1] > 1:
            return float((((m(x) - y) ** 2).mean(0) / y.var(0)).mean().sqrt())
        return float(((m(x) - y) ** 2).mean().sqrt() / y.std())


def relerr_each(m, x, y):
    with torch.no_grad():
        return [round(float(v), 4) for v in (((m(x) - y) ** 2).mean(0).sqrt() / y.std(0))]
from tvs_run import TASKS, data, anneal, structure

torch.set_num_threads(int(__import__("os").environ.get("THREADS", 2)))


def lbfgs(params, closure, steps):
    opt = torch.optim.LBFGS(params, lr=1, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
    for st in range(steps):
        opt.step(lambda: closure(st))


def nerr(m, x, y):
    """Scale-invariant error: sqrt of the mean over outputs of MSE_k / var(y_k)."""
    with torch.no_grad():
        return float((((m(x) - y) ** 2).mean(0) / y.var(0)).mean().sqrt())


def ablate(m, xtr, ytr, steps=30, fac=1.5, tol=0.003):
    """Occam step: try removing each hidden node, least important first; keep the removal if after a short refit
    the normalised error stays within max(fac x before, before + tol)."""
    def refit(st):
        loss = ((m(xtr) - ytr) ** 2).mean(); m.zero_grad(); loss.backward(); return loss
    params = [p for l in m.layers for p in l.parameters()] + [m.bias]
    removed = 0
    for l in range(1, len(m.widths) - 1):
        _, N = m.attribution(xtr)
        mi, mo = getattr(m, f"mask{l - 1}"), getattr(m, f"mask{l}")
        alive = [int(i) for i in torch.nonzero((mi.sum(1) > 0) & (mo.sum(0) > 0))[:, 0]]
        for i in sorted(alive, key=lambda i: float(N[l][i])):
            if int(((mi.sum(1) > 0) & (mo.sum(0) > 0)).sum()) <= 1: break
            base = nerr(m, xtr, ytr); state = {k: v.clone() for k, v in m.state_dict().items()}
            mi[i, :] = 0; mo[:, i] = 0
            lbfgs(params, refit, steps)
            new = nerr(m, xtr, ytr)
            if math.isfinite(new) and new <= max(fac * base, base + tol):
                removed += 1
            else:
                m.load_state_dict(state); mi, mo = getattr(m, f"mask{l - 1}"), getattr(m, f"mask{l}")
    return removed


def ablate2(m, xtr, ytr, steps=30, fac=1.5, tol=0.003, ncand=1):
    """Occam step with merging: for each hidden node r (least important first) try (a) deleting it, then
    (b) merging it into one of the ncand alive nodes most correlated with it: the survivor inherits the union of
    r's incoming and outgoing connections. Accept the first option whose short refit keeps the normalised error
    within max(fac x before, before + tol)."""
    def refit(st):
        loss = ((m(xtr) - ytr) ** 2).mean(); m.zero_grad(); loss.backward(); return loss
    params = [p for l in m.layers for p in l.parameters()] + [m.bias]
    done = 0
    for l in range(1, len(m.widths) - 1):
        _, N = m.attribution(xtr)
        mi, mo = getattr(m, f"mask{l - 1}"), getattr(m, f"mask{l}")
        alive = lambda: [int(i) for i in torch.nonzero((mi.sum(1) > 0) & (mo.sum(0) > 0))[:, 0]]
        for r in sorted(alive(), key=lambda i: float(N[l][i])):
            al = alive()
            if r not in al or len(al) <= 1: continue
            with torch.no_grad():
                h = xtr
                for k in range(l):
                    e = m.layers[k].edges(h); gv = m.votes(k) * getattr(m, f"mask{k}"); h = (e * gv[None]).sum(-1)
                hc = h - h.mean(0); hc = hc / hc.norm(dim=0).clamp_min(1e-12)
                cor = (hc[:, [r]] * hc).sum(0).abs()
            # merge only with a node that already shares an input or an output with r: a duplicate feature lives in
            # the same module; a union across modules would couple outputs that the data keep apart
            share = lambda s: bool(((mi[s] > 0) & (mi[r] > 0)).any() or ((mo[:, s] > 0) & (mo[:, r] > 0)).any())
            cands = [None] + sorted([s for s in al if s != r and share(s)], key=lambda s: -float(cor[s]))[:ncand]
            base = nerr(m, xtr, ytr); state = {k: v.clone() for k, v in m.state_dict().items()}
            for s in cands:
                if s is not None:
                    mi[s, :] = torch.maximum(mi[s, :], mi[r, :]); mo[:, s] = torch.maximum(mo[:, s], mo[:, r])
                mi[r, :] = 0; mo[:, r] = 0
                lbfgs(params, refit, steps)
                new = nerr(m, xtr, ytr)
                if math.isfinite(new) and new <= max(fac * base, base + tol):
                    done += 1; print(f"    layer {l}: node {r} " + ("deleted" if s is None else f"merged into {s}") + f", err {base:.4f} -> {new:.4f}", flush=True)
                    break
                m.load_state_dict(state)
    return done


def tvs(task, widths, seed, lam=1e-3):
    lam = lam * LAMF
    s_tr, s_te, s_va, s_no = dseeds(task, seed)
    xtr, ytr = data(task, 2000, s_tr); xte, yte = data(task, 2000, s_te); ytr = noisy(ytr, s_no)
    if int(os.environ.get("YSTD", 0)):   # each output standardised (train statistics)
        _mu, _sd = ytr.mean(0, keepdim=True), ytr.std(0, keepdim=True); ytr = (ytr - _mu) / _sd; yte = (yte - _mu) / _sd
    torch.manual_seed(seed); m = TVSKAN(widths, seed=seed, init=os.environ.get("INIT", "permuted"), squash=SQUASH, sal_mode=SAL,
                                        voting=bool(int(os.environ.get("VOTING", 1))))   # VOTING=0: ablation, no tensor voting
    if os.environ.get("TV_NMSR"): m.nms_r = float(os.environ["TV_NMSR"])   # NMS radius (exploratory knob; v3 = 1.0)
    if SQUASH == "range": m.update_ranges(xtr)
    def closure(st):
        anneal(m, max(0, st - DELAY) / (200 - DELAY))
        loss = ((m(xtr) - ytr) ** 2).mean() + lam * sum(l.coef.abs().mean() + l.base.abs().mean() for l in m.layers) + 1e-2 * m.repulsion()
        m.zero_grad(); loss.backward(); return loss
    opt = torch.optim.LBFGS(m.parameters(), lr=1, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
    good = {k: v.clone() for k, v in m.state_dict().items()}
    for st in range(200):
        opt.step(lambda: closure(st))
        if not all(torch.isfinite(p).all() for p in m.parameters()):
            # divergence guard: return to the last finite state and restart L-BFGS's memory
            m.load_state_dict(good)
            opt = torch.optim.LBFGS(m.parameters(), lr=0.5, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32)
            continue
        good = {k: v.clone() for k, v in m.state_dict().items()}
        if st % 5 == 0:
            m.accumulate(xtr[:512])
            if SQUASH == "range" and st < RUPD: m.update_ranges(xtr[:512], rate=0.5)
    anneal(m, 1.0); m.prune(xtr, thr=PTHR)
    if BAKE: m.bake()
    if MERGE: print("  merged nodes:", m.merge_nodes(xtr), flush=True)
    if TWOPHASE: m.to_range(xtr)
    def refit(st):
        loss = ((m(xtr) - ytr) ** 2).mean()
        m.zero_grad(); loss.backward(); return loss
    lbfgs([p for l in m.layers for p in l.parameters()] + [m.bias], refit, 100)
    if os.environ.get("SAVE"): torch.save({"m": m, "task": task, "seed": seed}, f"model/{os.environ['SAVE']}_{task}_{seed}.pt")
    if ABLATE:
        k = (ablate if ABLATE == 1 else ablate2)(m, xtr, ytr, steps=ASTEPS, tol=ATOL)
        print("  ablated nodes:", k, flush=True)
        if k: lbfgs([p for l in m.layers for p in l.parameters()] + [m.bias], refit, 100)   # final refit of the simplified graph
    if os.environ.get("FINALSAVE"):
        os.makedirs("edges", exist_ok=True); dump_edges("tvs", m, xtr, f"edges/tvs_{task}_{seed}.npz")
    with torch.no_grad():
        xva, yva = data(task, 2000, s_va)           # validation set (for choosing lambda), disjoint from test
        val = relerr(m, xva, yva)
    rmse = relerr(m, xte, yte)
    each = {"rel. RMSE per output": relerr_each(m, xte, yte)} if yte.shape[1] > 1 else {}
    save_final("tvs", m, xtr, task, seed, widths)
    return rmse, {"val RMSE": round(val, 4), **each, **structure([getattr(m, f"mask{l}") for l in range(len(widths) - 1)], thr=0.5)}


def ablate_pyk(m, ds, steps=60, fac=1.5, tol=0.03, ncand=1):
    """The TV-KAN Occam step (ablate2) transplanted onto a pruned pykan model, for the ablation study: per hidden node,
    least important first (pykan's node attribution), try deleting it, else merging it into the most correlated alive
    node that shares an input or an output with it (union of masks); 60-step refit; same acceptance rule."""
    xtr, ytr = ds["train_input"], ds["train_label"]
    def err():
        with torch.no_grad():
            return float((((m(xtr) - ytr) ** 2).mean(0) / ytr.var(0)).mean().sqrt())
    done = 0
    for l in range(1, len(m.width) - 1):
        m.attribute(); N = m.node_scores[l].detach()
        mi, mo = m.act_fun[l - 1].mask, m.act_fun[l].mask           # (in, out) masks: incoming [:, r], outgoing [r, :]
        alive = lambda: [int(i) for i in torch.nonzero((mi.data.sum(0) > 0) & (mo.data.sum(1) > 0))[:, 0]]
        for r in sorted(alive(), key=lambda i: float(N[i])):
            al = alive()
            if r not in al or len(al) <= 1: continue
            with torch.no_grad():
                m(xtr); h = m.acts[l]; hc = h - h.mean(0); hc = hc / hc.norm(dim=0).clamp_min(1e-12)
                cor = (hc[:, [r]] * hc).sum(0).abs()
            share = lambda s: bool(((mi.data[:, s] > 0) & (mi.data[:, r] > 0)).any() or ((mo.data[s] > 0) & (mo.data[r] > 0)).any())
            cands = [None] + sorted([s for s in al if s != r and share(s)], key=lambda s: -float(cor[s]))[:ncand]
            base = err(); state = {k: v.clone() for k, v in m.state_dict().items()}
            for s in cands:
                if s is not None:
                    mi.data[:, s] = torch.maximum(mi.data[:, s], mi.data[:, r]); mo.data[s] = torch.maximum(mo.data[s], mo.data[r])
                mi.data[:, r] = 0; mo.data[r] = 0
                try:
                    m.fit(ds, opt="LBFGS", steps=steps, lamb=0.0, log=10 ** 9, update_grid=False)
                    new = err()
                except Exception:
                    new = float("inf")
                if math.isfinite(new) and new <= max(fac * base, base + tol):
                    done += 1; print(f"    layer {l}: node {r} " + ("deleted" if s is None else f"merged into {s}") + f", err {base:.4f} -> {new:.4f}", flush=True)
                    break
                m.load_state_dict(state)
    return done


@torch.no_grad()
def save_final(kind, m, x, task, seed, widths):
    """After evaluation (reads the model only): the trained network (MODEL_OUT) and its edge curves on the training
    inputs (EDGES_OUT). TV-KAN: the whole module (load with the frozen tvs_kan.py) and its state_dict; pykan: state_dict
    with the pruned width and grid (rebuild KAN(width, grid=5, k=3) and load)."""
    meta = {"task": task, "seed": seed, "widths": widths, "lamf": os.environ.get("LAMF"), "kind": kind,
            "env": {k: os.environ.get(k) for k in ("SAL", "TENS", "NMS", "PTHR", "BAKE", "ABLATE", "ASTEPS", "ATOL", "TWOPHASE", "PYK_OCCAM")}}
    if os.environ.get("MODEL_OUT"):
        if kind == "tvs":
            torch.save({"model": m, "state_dict": m.state_dict(), **meta}, os.environ["MODEL_OUT"])
        else:
            torch.save({"state_dict": m.state_dict(), "width": [w if isinstance(w, int) else list(w) for w in m.width], "grid": 5, "k": 3, **meta}, os.environ["MODEL_OUT"])
    if os.environ.get("EDGES_OUT"):
        with torch.no_grad():
            dump_edges(kind, m, x[:256], os.environ["EDGES_OUT"])   # 256 training points keep the files small


def dump_edges(kind, m, x, path):
    """For the symbolic check: per layer, the node values feeding it (U: B x n_in), each edge's contribution to the
    next node value (Y: B x n_out x n_in; node affine of pykan folded in) and the active-edge mask (n_out x n_in)."""
    import numpy as np
    out = {}
    if kind == "tvs":
        h = x
        for l, layer in enumerate(m.layers):
            e = layer.edges(h); gv = m.votes(l) * getattr(m, f"mask{l}")
            Y = e * gv[None]
            out[f"U{l}"], out[f"Y{l}"], out[f"M{l}"] = h.numpy(), Y.numpy(), (getattr(m, f"mask{l}") > 0).numpy()
            h = Y.sum(-1)
        out["bias"] = m.bias.detach().numpy()
    else:
        h = x
        for l in range(m.depth):
            y, _, post, _ = m.act_fun[l](h)
            s = (m.node_scale[l] * m.subnode_scale[l])[None, :, None]
            Y = post * s
            out[f"U{l}"], out[f"Y{l}"], out[f"M{l}"] = h.numpy(), Y.numpy(), (m.act_fun[l].mask.T > 0).numpy()
            h = m.node_scale[l][None] * (m.subnode_scale[l][None] * y + m.subnode_bias[l][None]) + m.node_bias[l][None]
    out["pred"] = m(x).numpy()
    np.savez_compressed(path, **out)


def pyk(task, widths, seed):
    from kan import KAN
    s_tr, s_te, s_va, s_no = dseeds(task, seed)
    xtr, ytr = data(task, 2000, s_tr); xte, yte = data(task, 2000, s_te); ytr = noisy(ytr, s_no)
    if int(os.environ.get("YSTD", 0)):   # each output standardised (train statistics)
        _mu, _sd = ytr.mean(0, keepdim=True), ytr.std(0, keepdim=True); ytr = (ytr - _mu) / _sd; yte = (yte - _mu) / _sd
    ds = {"train_input": xtr, "train_label": ytr, "test_input": xte, "test_label": yte}
    m = KAN(width=widths, grid=5, k=3, seed=seed, auto_save=False)
    m.fit(ds, opt="LBFGS", steps=200, lamb=0.002 * LAMF, lamb_entropy=2.0, log=10 ** 9)
    m = m.prune(edge_th=0.05)
    try:
        m.fit(ds, opt="LBFGS", steps=100, log=10 ** 9, update_grid=False)
    except Exception as e:                       # pykan's refit can fail after pruning; report as such
        print("pykan refit failed:", type(e).__name__, flush=True)
    if int(os.environ.get("PYK_OCCAM", 0)):           # ablation: pykan + the TV-KAN Occam step
        k = ablate_pyk(m, ds)
        print("  ablated nodes:", k, flush=True)
        if k:
            try:
                m.fit(ds, opt="LBFGS", steps=100, log=10 ** 9, update_grid=False)
            except Exception as e:
                print("pykan refit failed:", type(e).__name__, flush=True)
    m.attribute()
    sal = [s.detach() / s.detach().max().clamp_min(1e-12) for s in m.edge_scores]
    if os.environ.get("FINALSAVE"):
        os.makedirs("edges", exist_ok=True); dump_edges("pyk", m, xtr, f"edges/pyk_{task}_{seed}.npz")
    with torch.no_grad():
        xva, yva = data(task, 2000, s_va)           # validation set (for choosing lambda), disjoint from test
        val = relerr(m, xva, yva)
    rmse = relerr(m, xte, yte)
    each = {"rel. RMSE per output": relerr_each(m, xte, yte)} if yte.shape[1] > 1 else {}
    save_final("pyk", m, xtr, task, seed, widths)
    return rmse, {"val RMSE": round(val, 4), **each, **structure(sal, thr=0.01)}


if __name__ == "__main__":
    args = sys.argv[1:]
    methods = [a for a in args if a in ("tvs", "pyk")] or ["tvs", "pyk"]
    tasks = [a for a in args if a in TASKS] or list(TASKS)
    out = {}
    for task in tasks:
        n_out = data(task, 4, 0)[1].shape[1]
        widths = [TASKS[task][0], WIDE, max(3, WIDE // 2), n_out] if task in ("two_sums", "bimt_comp") or task.startswith(("F_", "X_")) else [TASKS[task][0], WIDE, n_out]
        for key, name, fn in [("tvs", "TVS-KAN", tvs), ("pyk", "pykan", pyk)]:
            if key not in methods:
                continue
            runs = []
            for seed in ([int(s) for s in os.environ["SEEDLIST"].split(",")] if os.environ.get("SEEDLIST") else range(int(os.environ.get("SEEDS", 3)))):
                t = time.time(); rmse, st = fn(task, widths, seed)
                r = {"rel. RMSE": round(rmse, 4), **st, "sec": round(time.time() - t)}
                runs.append(r); print(task, name, seed, r, flush=True)
            out[f"{task} / {name}"] = runs
    json.dump(out, open(os.environ.get("JSON_OUT") or f"tvs_nms_{SAL}{PTHR}m{MERGE}a{ABLATE}b{BAKE}_y{os.environ.get('YSTD',0)}_{SQUASH}_tp{TWOPHASE}_u{RUPD}_d{DELAY}_w{WIDE}_n{NOISE}_" + "_".join(methods + tasks) + ".json", "w"), ensure_ascii=False, indent=1)
