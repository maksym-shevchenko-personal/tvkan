"""Held-out test set: the 19 two-variable dimensionless Feynman formulas of Liu's thesis, Table 2.10 (p. 73).
Fixed BEFORE any run of TV-KAN v3 on them. Ranges: from pykan's kan.feynman ranges of the original formula where the
mapping is direct, otherwise chosen to stay clear of singularities (marked 'mine'). Last field: Liu's smallest pruned
KAN shape reaching test RMSE < 1e-2 (best over seeds and depths, grid extended to G=200)."""
import math
import torch

PI = math.pi
t = torch
FEYN = {
    "I.6.2":     (lambda a, b: t.exp(-a ** 2 / (2 * b ** 2)) / t.sqrt(2 * PI * b ** 2), [[-1, 1], [0.5, 2]], [2, 2, 1]),
    "I.12.11":   (lambda a, b: 1 + a * t.sin(b), [[-1, 1], [0, 2 * PI]], [2, 2, 1]),
    "I.13.12":   (lambda a, b: a * (1 / b - 1), [[-1, 1], [0.5, 2]], [2, 2, 1]),                  # mine
    "I.15.3x":   (lambda a, b: (1 - a) / t.sqrt(1 - b ** 2), [[-1, 1], [-0.9, 0.9]], [2, 1, 1]),  # mine (|b|<1)
    "I.16.6":    (lambda a, b: (a + b) / (1 + a * b), [[-0.8, 0.8], [-0.8, 0.8]], [2, 2, 1]),
    "I.18.4":    (lambda a, b: (1 + a * b) / (1 + a), [[0.5, 2], [-1, 1]], [2, 2, 1]),            # mine
    "I.26.2":    (lambda a, b: t.asin(a * t.sin(b)), [[0, 0.99], [0, 2 * PI]], [2, 2, 1]),
    "I.27.6":    (lambda a, b: 1 / (1 + a * b), [[0.5, 2], [0.5, 2]], [2, 1, 1]),
    "I.30.3":    (lambda a, b: t.sin(a * b / 2) ** 2 / t.sin(b / 2) ** 2, [[0, 4], [0.4 * PI, 1.6 * PI]], [2, 4, 3, 1]),
    "I.30.5":    (lambda a, b: t.asin(a / b), [[-1, 1], [1, 1.5]], [2, 1, 1]),
    "I.37.4":    (lambda a, b: 1 + a + 2 * t.sqrt(a) * t.cos(b), [[0.1, 1], [0, 2 * PI]], [2, 2, 1]),   # mine (a)
    "I.40.1":    (lambda a, b: a * t.exp(-b), [[0, 1], [-1, 1]], [2, 2, 1]),                        # mine (b)
    "I.44.4":    (lambda a, b: a * t.log(b), [[0, 1], [0.5, 2]], [2, 2, 1]),
    "I.50.26":   (lambda a, b: t.cos(a) + b * t.cos(a) ** 2, [[0, 2 * PI], [0, 1]], [2, 3, 1]),
    "II.2.42":   (lambda a, b: (a - 1) * b, [[0, 2], [0, 1]], [2, 2, 1]),                           # mine (a)
    "II.11.27":  (lambda a, b: a * b / (1 - a * b / 3), [[0, 1], [0, 2]], [2, 1, 1]),
    "II.35.18":  (lambda a, b: a / (t.exp(b) + t.exp(-b)), [[0, 1], [0, 2]], [2, 1, 1]),            # mine (b)
    "II.38.3":   (lambda a, b: a / b, [[0, 1], [0.5, 2]], [2, 1, 1]),
    "III.10.19": (lambda a, b: t.sqrt(1 + a ** 2 + b ** 2), [[-1, 1], [-1, 1]], [2, 1, 1]),        # mine
}


def tasks():
    """Entries in the TASKS format of tvs_run: (n_in, f(x), true inputs, Liu's minimal shape, ranges)."""
    out = {}
    for name, (f, rng, shape) in FEYN.items():
        out["F_" + name] = (2, (lambda f: lambda x: f(x[:, 0], x[:, 1]))(f), [0, 1], shape, rng)
    return out
