# Real data with inputs scaled linearly to [-1, 1] (SCALE=minmax), frozen v3 — exploratory, 2026-12-14

Same pipeline and selection as Appendix C (pulsars: 5-fold CV of grid and sparsity weight; transits, nuclei: validation
split), 10 seeds, all three methods re-run; the only change is input scaling (z-scores -> linear map of the training
range to [-1, 1], as in the Feynman protocol). Decided after the pulsar grid diagnostic (../exploratory_pulsar_grid).

Pulsars (old = Appendix C, z-scores; new = min-max):
| | CV error (dex) old / new | exactly 3 physical inputs | e edge = log(1-e^2) | slope in log Pb |
|---|---|---|---|---|
| TV-KAN | 0.078 / 0.037 | 5/10 -> 10/10 | 1/10 -> 0/10 | -1.69 -> -1.68 |
| TV-KAN without Occam | – | 6/10 -> 10/10 | 1/10 -> 0/10 | -1.69 -> -1.68 |
| pykan | 0.048 / 0.071 | 9/10 -> 8/10 | 2/10 -> 2/10 | -1.69 -> -1.69 |

Transits (test RMS / median |res| in dex; k = radius ratio; distractors = Teff, [Fe/H], log dist, V):
| | RMS old -> new | k kept | no distractor kept | median edges |
|---|---|---|---|---|
| TV-KAN | 0.046 -> 0.046 | 4/10 -> 3/10 | 6/10 -> 10/10 | 5.5 -> 5.0 |
| TV-KAN without Occam | 0.051 -> 0.044 | 5/10 -> 3/10 | 5/10 -> 10/10 | 10.5 -> 8.5 |
| pykan | 0.037 -> 0.079 | 10/10 -> 10/10 | 6/10 -> 0/10 | 17.5 -> 98.5 |

Nuclei (B/A in keV per nucleon; validation-selected grid and sparsity weight; 10 seeds):
| | grid, λ factor old -> new | test RMS old -> new | median abs residual old -> new | pairing kept | median edges |
|---|---|---|---|---|---|
| TV-KAN | 3, 100 -> 5, 1 | 192 -> 187 | 22 -> 11 | 0/10 -> 0/10 | 5.5 -> 7 |
| TV-KAN without Occam | 3, 100 -> 5, 1 | 141 -> 170 | 11 -> 8 | 0/10 -> 0/10 | 9.5 -> 9.5 |
| pykan | 3, 1 -> 3, 1 | 85 -> 40 | 5.8 -> 6.3 | 3/10 -> 5/10 | 32.5 -> 37.5 |

With min-max inputs validation no longer picks the strong sparsity weight (λ factor 100 -> 1), yet TV-KAN still drops
the pairing class in every seed, with and without the Occam step. So the strong λ is not the cause, as Appendix C's
diagnosis had it. What remains is the fit: TV-KAN's test RMS (~190 keV per nucleon) is far above the size of the pairing
term for most nuclei (in the semi-empirical formula about 12/A^1.5 MeV per nucleon: ~190 keV at A = 16, ~12 keV at
A = 100), so the term carries little attribution and is pruned. Not checked here: attribution shares (models not fetched).
