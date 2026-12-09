"""Mercury transits 1677-1881 (Newcomb 1882, Astron. Papers I, pp. 451-452: observed Greenwich mean times of
GEOCENTRIC contacts, astronomical day = civil day starting at noon) vs a purely Newtonian N-body model.
Fit: anomalous perihelion precession (kappa, 43.26"/cy per unit), Mercury element corrections, solar-radius
corrections for internal/external contacts, Delta T (polynomial prior or free per transit)."""
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import mercury_nbody as NB

# (contact, year, month, astronomical day, h, m, s, weight, note) -- transcribed from the scan, pp. 451-452
ROWS = """II 1677 11 6 21 34 1 0.1
III 1677 11 7 2 47 27 0.1
III 1697 11 2 19 42 53 0.3
II 1723 11 9 2 26 52 2.0
II 1736 11 10 21 10 30 1.0
III 1736 11 10 23 48 51 1.0
II 1743 11 4 20 14 21 1.0
III 1743 11 5 0 45 5 1.5
II 1769 11 9 7 22 47 1.0
III 1769 11 9 12 9 51 0.2
II 1782 11 12 2 42 6 3.0 printed_III_grazing
III 1782 11 12 3 49 37 3.0 grazing
II 1789 11 5 0 53 2 2.0
III 1789 11 5 5 44 12 1.0
III 1802 11 8 23 41 5 3.0
II 1822 11 4 13 3 42 0.5
III 1822 11 4 15 45 18 1.0
II 1848 11 8 23 6 47 5.0
III 1848 11 9 4 28 8 0.3
II 1861 11 11 17 20 16 0.7
III 1861 11 11 21 18 20 5.0
II 1868 11 4 17 27 0 0.5
III 1868 11 4 21 0 9.8 6.0
II 1881 11 7 10 18 38 3.0
III 1881 11 7 15 35 54 3.0
II 1740 5 2 9 43 9 0.1
III 1753 5 5 22 6 0.5 1.5
II 1786 5 3 14 59 46.5 0.3 ambiguous_two_values_14h59m25s_15h0m8s
III 1786 5 3 20 21 27 2.0
II 1799 5 6 21 9 42 1.5
III 1799 5 7 4 30 32 2.0
II 1832 5 4 21 3 30 3.0
III 1832 5 5 3 46 40 3.0
II 1845 5 8 4 23 50 4.0
III 1845 5 8 10 49 7 4.0
II 1878 5 6 3 15 49.2 6.0
III 1878 5 6 10 43 41.2 4.0
IV 1677 11 7 2 49 33 0.1
IV 1690 11 9 19 28 54 0.2
IV 1697 11 2 19 44 39 0.3
IV 1736 11 10 23 51 50 0.6
IV 1743 11 5 0 46 54 0.7
IV 1756 11 6 18 54 34 0.3
IV 1769 11 9 12 11 26 0.2
IV 1782 11 12 3 56 6 1.0 grazing
IV 1789 11 5 5 46 8 0.2
IV 1802 11 8 23 42 34 1.2
IV 1822 11 4 15 48 13 0.2
IV 1848 11 9 4 29 40 0.2 printed_Nov_8
IV 1861 11 11 21 20 27 1.5
IV 1868 11 4 21 2 33 2.0
IV 1881 11 7 15 37 33 1.5
IV 1753 5 5 22 8 45 1.0
IV 1786 5 3 20 25 3 1.0
IV 1799 5 7 4 33 16 1.0
IV 1832 5 5 3 49 52 1.2
IV 1845 5 8 10 52 35 1.0
IV 1878 5 6 10 46 23 1.5"""


def jd_greg(y, mo, d):
    a = (14 - mo) // 12; yy = y + 4800 - a; mm = mo + 12 * a - 3
    return d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045 - 0.5   # JD at 0h civil


def delta_t(y):
    """Espenak & Meeus (2006) polynomials (Morrison & Stephenson), seconds, plus the lunar-acceleration term."""
    if y < 1700: t = y - 1600; v = 120 - 0.9808 * t - 0.01532 * t ** 2 + t ** 3 / 7129
    elif y < 1800: t = y - 1700; v = 8.83 + 0.1603 * t - 0.0059285 * t ** 2 + 0.00013336 * t ** 3 - t ** 4 / 1174000
    elif y < 1860:
        t = y - 1800
        v = (13.72 - 0.332447 * t + 0.0068612 * t ** 2 + 0.0041116 * t ** 3 - 0.00037436 * t ** 4
             + 0.0000121272 * t ** 5 - 0.0000001699 * t ** 6 + 0.000000000875 * t ** 7)
    else: t = y - 1860; v = 7.62 + 0.5737 * t - 0.251754 * t ** 2 + 0.01680668 * t ** 3 - 0.0004473624 * t ** 4 + t ** 5 / 233174
    return v - 0.000012932 * (y - 1955) ** 2


def table():
    recs = []
    for line in ROWS.splitlines():
        p = line.split()
        c, y, mo, d, h, mi, s, w = p[0], int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5]), float(p[6]), float(p[7])
        jd_ut = jd_greg(y, mo, d) + 0.5 + (h + mi / 60 + s / 3600) / 24        # astronomical day starts at noon
        dec = y + (mo - 0.5) / 12
        recs.append({"contact": c, "transit": f"{y}-{mo:02d}", "year": dec, "jd_ut": jd_ut, "w": w,
                     "dT_poly": delta_t(dec), "note": p[8] if len(p) > 8 else ""})
    return pd.DataFrame(recs)


def contact_times(eph, epoch, T, kappa=0.0, delta=None, dR_int=0.0, dR_ext=0.0, half=0.15, step=0.002, emb=None):
    """Predicted TT (JD) of each geocentric contact, searched near T.jd_ut + dT_poly."""
    guess = T.jd_ut.values + T.dT_poly.values / 86400
    grids = [np.arange(g - half, g + half + 1e-9, step) for g in guess]
    allt = np.concatenate(grids)
    P = NB.run(eph, epoch, allt, kappa, delta, emb_delta=emb)
    out = []; k = 0
    for g, c in zip(grids, T.contact.values):
        n = len(g); sl = slice(k, k + n); k += n
        cs = {b: CubicSpline(g, P[b][sl], axis=0) for b in ("Sun", "Mercury", "Earth")}
        def sep(t):
            E = cs["Earth"](t)
            tm = t; ts = t
            for _ in range(3):
                tm = t - np.linalg.norm(cs["Mercury"](tm) - E) / NB.C_AU_DAY
                ts = t - np.linalg.norm(cs["Sun"](ts) - E) / NB.C_AU_DAY
            um, us = cs["Mercury"](tm) - E, cs["Sun"](ts) - E
            dm, ds = np.linalg.norm(um), np.linalg.norm(us)
            th = np.arccos(np.clip(um @ us / dm / ds, -1, 1))
            rs = np.arcsin(NB.R_SUN_KM / NB.AU / ds); rm = np.arcsin(NB.R_MERC_KM / NB.AU / dm)
            target = rs - rm + np.radians(dR_int / 3600) if c in ("II", "III") else rs + rm + np.radians(dR_ext / 3600)
            return th - target
        f = np.array([sep(t) for t in g])
        # ingress-type (II): separation decreasing through target; egress (III, IV): increasing
        cand = [i for i in range(n - 1) if f[i] * f[i + 1] < 0 and ((f[i] > f[i + 1]) == (c == "II"))]
        if not cand: out.append(np.nan); continue
        i = min(cand, key=lambda j: abs(g[j] - g[n // 2]))
        out.append(brentq(sep, g[i], g[i + 1], xtol=1e-9))
    return np.array(out)


PARAMS = ["kappa", "M_da", "M_de", "M_dinc", "M_dOmega", "M_domega", "M_dl", "E_da", "E_dl", "E_de", "E_domega", "dR_int", "dR_ext"]
STEP = {"kappa": 0.05, "M_da": 1e-9, "M_de": 1e-7, "M_dinc": 1e-7, "M_dOmega": 1e-7, "M_domega": 1e-7, "M_dl": 1e-7,
        "E_da": 1e-9, "E_dl": 1e-7, "E_de": 1e-7, "E_domega": 1e-6, "dR_int": 1.0, "dR_ext": 1.0}


def predict(eph, epoch, T, p):
    md = {k[1:]: p[k] for k in p if k.startswith("M_") and p[k] != 0}
    md = {"d" + k[1:] if not k.startswith("d") else k: v for k, v in md.items()}
    md = {k: p["M_" + k] for k in ["da", "de", "dinc", "dOmega", "domega", "dl"] if p.get("M_" + k, 0) != 0}
    ed = {k: p["E_" + k] for k in ["da", "de", "domega", "dl"] if p.get("E_" + k, 0) != 0}
    return contact_times(eph, epoch, T, p.get("kappa", 0.0), md or None, p.get("dR_int", 0.0), p.get("dR_ext", 0.0), emb=ed or None)


def jacobian(eph, epoch, T, p, names):
    base = predict(eph, epoch, T, p); J = np.zeros((len(T), len(names)))
    for j, n in enumerate(names):
        q = dict(p); q[n] = q.get(n, 0.0) + STEP[n]
        J[:, j] = (predict(eph, epoch, T, q) - base) * 86400 / STEP[n]      # seconds per unit
    return base, J
