"""Synthetic structure tasks on 8-10 inputs (x_i ~ U[-1, 1]), added after the v3 freeze to test what RMSE and edge
counts do not show: modules, cross-module links, a feature shared by several outputs, pairwise interactions and a
weak interaction. Each entry: (n_in, f, true active inputs per output, a minimal width hint) as in tvs_run.TASKS.

X_weak_e<eps>: tasks are registered for every eps listed in the environment variable X_WEAK_EPS (comma separated)
plus eps = 0; the job runner sets the list after the eps = 0 stage (eps relative to the fit error of f0)."""
import math
import os
import torch

PI = math.pi


def f_modules(x):
    return torch.tanh(torch.sin(PI * x[:, 0]) + 0.7 * x[:, 1] ** 2 + x[:, 2]) + \
        0.8 * torch.sin(1.2 * (x[:, 3] + 0.8 * x[:, 4] ** 2 - 0.6 * x[:, 5]))


def link(c):
    return lambda x: f_modules(x) + c * x[:, 2] * x[:, 3]


def h_shared(x):
    return torch.sin(PI * x[:, 0]) + 0.6 * x[:, 1] ** 2 + 0.5 * torch.tanh(2 * x[:, 2])


def f_shared(x):
    h = h_shared(x)
    return torch.stack([torch.tanh(h + 0.6 * x[:, 3]), torch.sin(1.3 * h) + 0.5 * x[:, 4] ** 2, (h - 0.5 * x[:, 5]) ** 2], 1)


RING_C = [1 - 0.07 * i for i in range(8)]


def f_ring(x):
    return sum(RING_C[i] * x[:, i] * x[:, (i + 1) % 8] for i in range(8))


_F0 = None


def f0_moments():
    """Mean and std of f_modules over U[-1, 1]^6, from 10^6 points with a fixed generator (computed once)."""
    global _F0
    if _F0 is None:
        g = torch.Generator().manual_seed(20261211)
        x = torch.rand(10 ** 6, 6, generator=g, dtype=torch.float64) * 2 - 1
        y = f_modules(x)
        _F0 = (float(y.mean()), float(y.std()))
    return _F0


def weak(eps):
    def f(x):
        mu, sd = f0_moments()
        return (f_modules(x) - mu) / sd + 3 * eps * x[:, 1] * x[:, 8]
    return f


def weak_name(eps):
    return f"X_weak_e{eps:.5f}"


def tasks():
    T = {
        "X_modules": (8, f_modules, [0, 1, 2, 3, 4, 5], [8, 2, 2, 1]),
        "X_link_c0.2": (8, link(0.2), [0, 1, 2, 3, 4, 5], [8, 3, 2, 1]),
        "X_link_c0.5": (8, link(0.5), [0, 1, 2, 3, 4, 5], [8, 3, 2, 1]),
        "X_shared": (8, f_shared, [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]], [8, 4, 3, 3]),
        "X_ring": (8, f_ring, list(range(8)), [8, 16, 1]),
    }
    eps = [0.0] + [float(e) for e in os.environ.get("X_WEAK_EPS", "").split(",") if e.strip()]
    for e in eps:
        T[weak_name(e)] = (10, weak(e), [0, 1, 2, 3, 4, 5] + ([8] if e > 0 else []), [10, 3, 2, 1])
    return T
