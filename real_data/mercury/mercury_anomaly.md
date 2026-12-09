# Mercury's anomalous perihelion motion from Newcomb's transit timings 1677-1881, without GR

## Data
58 geocentric contact times (contacts II and III of 23 transits, plus 21 exterior contacts IV), Greenwich mean time,
astronomical day (starts at noon), with Newcomb's weights: Newcomb (1882), Astron. Papers Am. Ephemeris I, pp. 451-452,
transcribed from the scan (mercury_transits.csv). Printed oddities kept and flagged: 1782 first contact printed "III"
(it is ingress, II); 1786 ingress has two values (mean used, weight 0.3); 1848 exterior contact printed Nov 8 (Nov 9).

## Model
Purely Newtonian N-body (REBOUND IAS15): Sun, 8 planets, Moon; states from DE440s at 1880-01-01 TDB, integrated back.
Code check: against DE440 over 1880-1960 the model's perihelion of Mercury lags by 42.85"/cy (the GR part it lacks).
Contacts: geocentric apparent separation with light time; Sun 695700 km, Mercury 2439.7 km plus fitted radius corrections.
Anomaly: one free amplitude of an extra central 1/r^2 potential (REBOUNDx gr_potential used only as a precession generator),
calibrated at 43.26"/cy per unit. Also fitted: 6 Mercury elements, 4 Earth-Moon barycentre elements, radius corrections for
internal and external contacts, Delta T per transit with prior = Espenak-Meeus polynomials (Morrison & Stephenson),
sigma 10 s before 1720, 3 s to 1800, 1 s to 1860, 0.5 s after. Robust (Cauchy) weighted least squares, 5 s / sqrt(weight).

## Result
| | anomaly ("/cy) |
|---|---|
| fit, Delta T prior | 45.5 |
| bootstrap over transits (68%) | 44.2 (36.9 .. 54.1) |
| leave-one-transit-out range | 41.4 .. 51.0 |
| Delta T free per transit | not determined (bootstrap 9 .. 626) |
| literature (obs. minus Newtonian, Sciama table) | 42.59 +- 0.5 |
| GR | 42.98 |

Fit quality: chi2/dof 4.48 with no extra perihelion motion, 1.56 with it; median |C-O| 4.8 s vs 2.3 s.

Synthetic test (same dates and weights, noise 5 s/sqrt(w), Delta T off its polynomial by the prior width, 20 draws each):
planted 0 / 43 / 80 "/cy -> recovered -0.3 / 43.4 / 79.9 (68% width about +-2).
The real-data bootstrap spread (about +-9) is ~4x the synthetic one: the observations carry extra systematic scatter
(contact definition, black drop, clock errors) beyond Newcomb's weights.

![Residuals of the contact times](mercury_transit_residuals.png)

Residuals (computed minus observed) of the 58 contact times: (a) Newtonian model only, (b) with the fitted extra perihelion motion.
Marker area is proportional to Newcomb's weight.

## Caveats
- Transits alone cannot separate Mercury's motion from Earth's clock: with Delta T free per transit the anomaly is undetermined.
  The result therefore rests on the Delta T polynomials (lunar occultations; lunar tidal acceleration -26"/cy^2). If those
  polynomials used Mercury transits for 1677-1860, part of the chain is circular; to be checked.
- Initial states from DE440 (fitted with GR to modern data); their effect is absorbed by the fitted elements.
- Newcomb's geocentric reduction used his tables for parallax (small terms).

## Into the formula (mercury_joint_fit_v2.csv)
With our point (45.5 +- 8.6) the mass exponent is p = 0.58 (0.41..0.67): ~20% precision of the transit anomaly is too weak
to pin p; the literature value (+-0.5) gives p = 0.674 (0.647..0.701). GR: 2/3.
