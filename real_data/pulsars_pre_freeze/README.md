# Periastron / perihelion advance: TVS-KAN on raw ATNF data + Solar system

Data: ATNF Pulsar Catalogue v2.9.0 (psrcat_pkg.tar.gz), raw. No general-relativity formula is used in training.

## Cleaning (pulsar_omdot_table.csv, column `flag`)
- 77 binaries with OMDOT -> 44 kept: 26 globular-cluster, 6 main-sequence companion, 1 catalogue copy error removed
  (J1600-3053: OMDOT equals ECC).
- Then: J0737-3039B dropped (same system as A); OMDOT significance >= 3 sigma -> 40 systems.
- Unit fix: J1915+1606 GAMMA (catalogue 4.307e-6 s, published 4.307 ms), value and error x1000.
- Robust (Cauchy) loss; J2234+0944 (ultralight companion, OMDOT 1000x low) is rejected by the models themselves.

## Stage 1: no masses (psr_stage1.py, psr_symbolic.py)
Inputs: log Pb, e, log mass-function, log P_spin, log DM (last two irrelevant). Target: log OMDOT.
- Distractors dropped in 10/10 seeds by TVS-KAN and pykan.
- TVS-KAN with range grid (no tanh): edge log Pb linear 10/10; edge e = log(1-e^2) 9/10 (symR_tvs_log.json).
- pykan: e-edge = e^2 (10/10); with Pb in linear scale pykan puts log on the Pb edge in 7/10.
- Slope without masses ~ -1.69: mass is missing and correlates with Pb (NS-NS short Pb, He-WD long Pb).

## Variant 2: double pulsar without GR
Kepler (R = x_B/x_A, mass function) + inclination bound from B's light cylinder (i >= 81.4 deg):
M = 2.586-2.675 Msun, constant k in [2.934, 3.001] (GR: 3).

## Stage 2-3: latent masses (psr_stage2.py, psr_stage3.py)
- Mass dependence is NOT identifiable from the catalogue alone (latent masses become system identifiers;
  three-law fit with GAMMA (8) and H3 (9) leaves masses at priors). Negative result, documented.
- With class-prior masses: NS-NS masses learned within ~5% of GR values (stage2_masses.csv).

## Stage 4: pulsars + Mercury (mercury_joint_fit.csv)
Formula form from the network's symbolic stage: omega ~ Pb^a (1-e^2)^b M^p.
Mercury anomaly = observed 574.10+-0.41 minus Newtonian 531.513+-0.30 = 42.59+-0.5 "/cy (Sciama table, via arXiv:1106.2202).

| data | a | b | p |
|---|---|---|---|
| pulsars only | -1.668 (-1.672..-1.664) | -1.01 | 0.57 (0.39..0.71) |
| pulsars + Mercury | -1.667 (-1.671..-1.663) | -1.00 (-1.05..-0.97) | 0.674 (0.648..0.699) |
| pulsars + Newcomb 1895 residuals | -1.666 | -1.00 | 0.682 (0.650..0.709) |
| GR | -5/3 | -1 | 2/3 |

Dimensional consistency p + a + 1: -0.095 without Mercury, +0.008 with Mercury.

Caveats: smoothness in Pb comes from the symbolic stage (joint KAN + one Mercury point degenerates);
class-prior pulsar masses are an astrophysical assumption; Mercury anomaly is a published obs.-minus-Newton value.
