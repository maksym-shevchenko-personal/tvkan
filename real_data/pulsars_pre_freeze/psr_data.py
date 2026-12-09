"""Binary-pulsar table from the raw ATNF catalogue (psrcat.db inside psrcat_pkg.tar.gz).
Only Newtonian (Kepler) quantities are derived here; no relativistic formula is used."""
import re, tarfile
import numpy as np
import pandas as pd

T_SUN = 4.925490947e-6      # G M_sun / c^3 [s]: unit conversion for the Kepler mass function only
KEYS = ['PB', 'ECC', 'EPS1', 'EPS2', 'A1', 'OMDOT', 'GAMMA', 'PBDOT', 'H3', 'STIG', 'SINI', 'M2', 'P0', 'F0', 'DM']


def read_db(tar_path):
    with tarfile.open(tar_path) as t:
        m = [m for m in t.getmembers() if m.name.endswith('psrcat.db')][0]
        raw = t.extractfile(m).read().decode('latin-1')
    recs, cur = [], {}
    for line in raw.splitlines():
        if line.startswith('@'):
            if cur: recs.append(cur)
            cur = {}; continue
        if not line.strip() or line.startswith('#'): continue
        p = line.split()
        if len(p) > 1:
            cur[p[0]] = p[1]
            if len(p) > 2 and re.match(r'^[0-9.eE+-]+$', p[2]): cur[p[0] + '_ERR'] = p[2]
    if cur: recs.append(cur)
    return raw, recs


def val_err(rec, key):
    """ATNF quotes the uncertainty in units of the last digit(s) of the value."""
    v = rec.get(key); e = rec.get(key + '_ERR')
    if v is None: return np.nan, np.nan
    try: x = float(v)
    except ValueError: return np.nan, np.nan
    if e is None: return x, np.nan
    m = re.match(r'^[-+]?(\d*)\.?(\d*)(?:[eE]([-+]?\d+))?$', v)
    dec = len(m.group(2)) if m else 0
    ex = int(m.group(3)) if m and m.group(3) else 0
    return x, float(e) * 10.0 ** (ex - dec)


def table(tar_path):
    raw, recs = read_db(tar_path)
    rows = []
    for rec in recs:
        if 'OMDOT' not in rec: continue
        row = {'psr': rec['PSRJ'], 'assoc': rec.get('ASSOC', ''), 'comp': rec.get('BINCOMP', '')}
        for k in KEYS:
            row[k], row[k + '_err'] = val_err(rec, k)
        rows.append(row)
    D = pd.DataFrame(rows)
    miss = D.ECC.isna() & D.EPS1.notna()                      # ELL1-type solutions
    D.loc[miss, 'ECC'] = np.hypot(D.EPS1[miss], D.EPS2[miss].fillna(0))
    D.loc[miss, 'ECC_err'] = np.hypot(D.EPS1_err[miss].fillna(0), D.EPS2_err[miss].fillna(0))
    D['P0'] = D.P0.fillna(1 / D.F0)
    D['flag'] = ''
    D.loc[D.assoc.str.contains('GC', na=False), 'flag'] += 'globular cluster;'
    D.loc[D.comp.str.contains('MS', na=False), 'flag'] += 'main-sequence companion;'
    D.loc[D.OMDOT == D.ECC, 'flag'] += 'OMDOT equals ECC (catalogue copy error);'
    D.loc[D.OMDOT <= 0, 'flag'] += 'OMDOT<=0;'
    D.loc[D.ECC.isna() | D.A1.isna(), 'flag'] += 'missing ECC/A1;'
    D['GAMMA_fixed'] = D.GAMMA
    ht = D.psr == 'J1915+1606'
    D.loc[ht, 'GAMMA_fixed'] = D.GAMMA[ht] * 1e3            # catalogue 4.307e-6 s vs published 4.307 ms
    D['massfn'] = 4 * np.pi ** 2 * D.A1 ** 3 / (T_SUN * (D.PB * 86400) ** 2)   # Kepler, M_sun
    D['ctype'] = D.comp.str.extract(r'^([A-Za-z]+)')[0].fillna('?')
    return raw, D
