"""Purely Newtonian Solar-system model for the Mercury-transit analysis.
Initial state from DE440s at an epoch (TDB); bodies: Sun, Mercury, Venus, Earth, Moon, Mars, Jupiter..Neptune
(outer planets as system barycentres). Optional extra central potential ~ 1/r^2 on all bodies around the Sun
(REBOUNDx 'gr_potential', used ONLY as a tunable apsidal-precession generator with amplitude kappa >= 0)."""
import numpy as np
import rebound
from jplephem.spk import SPK

AU = 149597870.7                      # km
DAY = 86400.0
# GM [km^3/s^2], DE440 values
GM = {"Sun": 132712440041.279419, "Mercury": 22031.868551, "Venus": 324858.592, "Earth": 398600.435507,
      "Moon": 4902.800118, "Mars": 42828.375816, "Jupiter": 126712764.1, "Saturn": 37940584.8418,
      "Uranus": 5794556.4, "Neptune": 6836527.10058}
TO_AU_DAY = DAY ** 2 / AU ** 3
C_AU_DAY = 299792.458 * DAY / AU
R_SUN_KM = 695700.0
R_MERC_KM = 2439.7
IDX = {n: i for i, n in enumerate(GM)}
_KEEP = []


class Ephem:
    def __init__(self, path):
        self.k = SPK.open(path)

    def state(self, name, jd):
        k = self.k
        seg = {"Sun": [(0, 10)], "Mercury": [(0, 1)], "Venus": [(0, 2)], "Earth": [(0, 3), (3, 399)],
               "Moon": [(0, 3), (3, 301)], "Mars": [(0, 4)], "Jupiter": [(0, 5)], "Saturn": [(0, 6)],
               "Uranus": [(0, 7)], "Neptune": [(0, 8)]}[name]
        p = np.zeros(3); v = np.zeros(3)
        for a, b in seg:
            pp, vv = k[a, b].compute_and_differentiate(jd)
            p += pp; v += vv                               # km, km/day
        return p / AU, v / AU


def build(eph, epoch_jd, kappa=0.0, merc_delta=None, emb_delta=None):
    """merc_delta: dict of small changes to Mercury's heliocentric osculating elements at epoch
    (da [AU], de, dinc, dOmega, domega, dl [rad])."""
    sim = rebound.Simulation(); sim.G = 1.0
    names = list(GM)
    for n in names:
        p, v = eph.state(n, epoch_jd)
        sim.add(m=GM[n] * TO_AU_DAY, x=p[0], y=p[1], z=p[2], vx=v[0], vy=v[1], vz=v[2])
    if merc_delta:
        sun = sim.particles[IDX["Sun"]]; me = sim.particles[IDX["Mercury"]]
        o = me.orbit(primary=sun)
        el = dict(a=o.a, e=o.e, inc=o.inc, Omega=o.Omega, omega=o.omega, l=o.l)
        for k_, dv in merc_delta.items():
            el[k_[1:]] += dv
        new = rebound.Particle(simulation=sim, primary=sun, m=me.m, **el)
        me.x, me.y, me.z, me.vx, me.vy, me.vz = new.x, new.y, new.z, new.vx, new.vy, new.vz
    if emb_delta:      # change the Earth-Moon barycentre orbit, moving Earth and Moon together
        sun = sim.particles[IDX["Sun"]]; ea = sim.particles[IDX["Earth"]]; mo = sim.particles[IDX["Moon"]]
        mt = ea.m + mo.m
        b = np.array([(ea.m * np.array(getattr(ea, q)) + mo.m * np.array(getattr(mo, q))) / mt for q in ("xyz", "vxyz")])
        emb = rebound.Particle(simulation=sim, m=mt, x=b[0][0], y=b[0][1], z=b[0][2], vx=b[1][0], vy=b[1][1], vz=b[1][2])
        o = emb.orbit(primary=sun, G=sim.G)
        el = dict(a=o.a, e=o.e, inc=o.inc, Omega=o.Omega, omega=o.omega, l=o.l)
        for k_, dv in emb_delta.items():
            el[k_[1:]] += dv
        new = rebound.Particle(simulation=sim, primary=sun, m=mt, **el)
        dp = np.array(new.xyz) - b[0]; dv = np.array(new.vxyz) - b[1]
        for p in (ea, mo):
            p.x, p.y, p.z = (np.array(p.xyz) + dp).tolist(); p.vx, p.vy, p.vz = (np.array(p.vxyz) + dv).tolist()
    sim.move_to_com()
    sim.integrator = "ias15"; sim.t = 0.0
    if kappa > 0:
        import reboundx
        rx = reboundx.Extras(sim)
        g = rx.load_force("gr_potential"); rx.add_force(g)
        g.params["c"] = C_AU_DAY / np.sqrt(kappa)          # strength ~ kappa
        _KEEP.append(rx)                                    # keep the extras object alive
    return sim, names


def run(eph, epoch_jd, t_jd, kappa=0.0, merc_delta=None, bodies=("Sun", "Mercury", "Earth"), emb_delta=None):
    """Positions [AU] of the requested bodies at TDB Julian dates t_jd (any order)."""
    sim, names = build(eph, epoch_jd, kappa, merc_delta, emb_delta)
    t = np.asarray(t_jd, float); order = np.argsort(np.abs(t - epoch_jd)); out = {b: np.zeros((len(t), 3)) for b in bodies}
    # integrate outward from the epoch in both directions
    for sgn in (+1, -1):
        idx = [i for i in order if np.sign(t[i] - epoch_jd) in (sgn, 0)]
        if not idx: continue
        s2, _ = build(eph, epoch_jd, kappa, merc_delta, emb_delta) if sgn == -1 else (sim, names)
        for i in sorted(idx, key=lambda j: abs(t[j] - epoch_jd)):
            s2.integrate(t[i] - epoch_jd, exact_finish_time=1)
            for b in bodies:
                p = s2.particles[IDX[b]]; out[b][i] = (p.x, p.y, p.z)
    return out


def perihelion_longitude(pos_sun, vel_sun, pos_m, vel_m, gm):
    """Longitude of perihelion of Mercury (heliocentric, ICRF-equatorial frame), rad."""
    r = pos_m - pos_sun; v = vel_m - vel_sun
    h = np.cross(r, v); evec = np.cross(v, h) / gm - r / np.linalg.norm(r)
    return np.arctan2(evec[1], evec[0]), evec
