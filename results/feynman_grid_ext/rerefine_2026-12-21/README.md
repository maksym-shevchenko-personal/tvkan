# Grid-extension refinements recomputed on 2026-12-21

13 of the 950 selected-λ refinements in `../refine_at_selected_lambda.csv` were recomputed after two harness
corrections, with `code/ext_refine.py` as it is now, in a 2-core cloud container (not the t2d-standard-8 machine type
of the other runs):

- `pykocc` on F_I.16.6, seeds 0–9, λ ×0.3: the earlier refinements were run at λ ×3, chosen by the old tie rule;
  under the final rule (ties go to the smaller multiplier) λ ×0.3 is selected, so its models are refined here.
- `bimt` on F_I.18.4 seeds 1 and 9 (λ ×0.3) and F_II.35.18 seed 0 (λ ×1): the switch from the tanh grid to the
  data-range grid is now kept only if the 5-interval VALIDATION error changes by at most 1 %; it was decided on the test
  error before. Over the 190 selected BIMT runs the old rule kept the switch in none, the new one in these 3.

Effect on the paper: pykan + Occam 158 → 159 runs solved, exact structure 69 → 70 of 80; BIMT-KAN 189 → 188
(F_I.18.4 seed 1 now selects 50 intervals on validation, where its test error is 0.0107).
