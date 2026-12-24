# TODO: правки по ревью препринта TV-KAN

Источник: ревью [TV-KAN_release.md](paper/TV-KAN_release.md) от 2026-12-21, повторная проверка от 2026-12-22.

## P0 — Выполнено / осталось добить перед arXiv

- [x] **Разобраться с `MISS 10 [('pykocc', 'F_I.16.6')]`**: пересчитано на `λ × 0.3` по правилу разрешения ничьих; `MISS 0 []` в [ext_out.txt](results/feynman_tables/ext_out.txt#L30).
- [x] **Поправить устаревший заголовок в [analyze_tables.py](code/analyze_tables.py)**: `"McNemar, 2x2 at 5 seeds"` → `"10 seeds"`.
- [x] **Убрать утечку test set при выборе `to_range` для BIMT-KAN** в [ext_refine.py](code/ext_refine.py#L86-L88): переведено на `xva, yva`; пересчитаны 3 затронутых прогона (`F_I.18.4` s1/s9, `F_II.35.18` s0).
- [x] **Добавить формулу `I.18.4` в обсуждение сепарабельности (Section 6)**: добавлены `--with-I.18.4` и sensitivity-расчёты в Section 6.
- [x] **Уточнить Abstract**: явно указаны `184/190` (без Occam), `186/190` (с Occam) и `158/190` (совпадение графа).
- [x] **Добавить тест на уровне формул рядом с McNemar (Section 5)**: добавлен `signtest()` в `analyze_tables.py` и в текст статьи.
- [x] **Поправить арифметику прироста от grid extension** в [TV-KAN_release.md](paper/TV-KAN_release.md#L116) (`pykan + Occam`: `10` → `11`, `BIMT`: `6` → `5`).
- [x] **Поправить формулировку про правило прунинга BIMT** в [TV-KAN_release.md](paper/TV-KAN_release.md#L234) (`5% layer-saliency` вместо `same 5% saliency rule as TV-KAN`).
- [x] **Обновить [README.md](README.md)** (числа для `pykan + Occam` и `BIMT-KAN`, McNemar, sign test, `--with-I.18.4`, папки `results/feynman_ablation/` и `results/symbolic_rerun/`).
- [x] **Пересобрать [TV-KAN_release.pdf](paper/TV-KAN_release.pdf)** после правок строк 116 и 234: `bash paper/tools/build_pdf.sh`. Правки строк 116 и 234 перенесены и в релизный документ.
- [x] **Перегенерировать [table3_validation_grid.csv](results/feynman_grid_ext/table3_validation_grid.csv)** из обновлённого `refine_at_selected_lambda.csv` (был файл от 17 дек, строка `I.18.4` для BIMT-KAN старая: `10, 6, 10.5, 7.38e-5` вместо `9, 11 (6), 9.2×10⁻⁵`). Теперь его пишет `code/table3_csv.py`; на старом `refine_at_selected_lambda.csv` скрипт воспроизводит прежний файл без расхождений. Кроме `I.18.4`, изменилась медиана ошибки BIMT-KAN на `II.35.18`: `5.0×10⁻⁵` → `4.8×10⁻⁵` (пересчёт s0); в Table 3 поправлено.

## P1 — Усиление перед рецензируемой подачей

- [x] **Обновить Table 4 (symbolic recovery)** на сохранённых моделях single-machine rerun (`results/symbolic_rerun/`, `3/10/6` vs `1/9/9`). *(Опционально позже: расширить с 1 сида на все 10 сидов и все варианты 2×2.)*
- [x] **Обновить Table 6 (voting-off ablation на Feynman)**: прогнано на 190 парах (19 × 10 сидов, `t2d-standard-8`) в `results/feynman_ablation/`.
- [x] **Уточнить ограничения бейзлайна BIMT-KAN (Section 10)**: явно отмечены отсутствие neuron swapping, правило прунинга `5% layer-saliency` и `tanh` сетка.
- [x] **Отполировать подпись графика [seed_spread_edges.png](paper/seed_spread_edges.png)**: указаны все 10 сидов и пояснено, почему показаны 3 метода из 5. *(Опционально: добавить лёгкую горизонтальную сетку `y = 20, 40`.)*
- [ ] **Расширить Appendix D (проверка сброса истории L-BFGS)**: сейчас проверена только 1 формула (`I.12.11`, 3 сида); добавить ещё 2–3 формулы.
- [x] *(Справка)* **Проверить единообразие времени обучения**: Table 7 (`seeds 0–4`, все 3 `λ`) и `ext_out.txt` (выбранный `λ`, `seeds 0–9`) подписаны корректно.

## P2 — Идеи и заметки для v4

- [x] **Зафиксировать ограничение симметричной сетки `Spline.to_range` в тексте (Section 10)**.
- [ ] **Реализовать асимметричную сетку в `Spline.to_range`** ([tvs_kan.py](code/tvs_kan.py#L45-L50)) в v4: `[lo, hi]` per edge/node с аккуратным поведением за границами.
- [ ] **Отдельный отложенный эксперимент для слабых входов и произведений** (Section 11): pruning по validation importance вместо фиксированного 3%, многомерные Feynman-формулы, voting-off на Feynman с выбором `λ` по validation и grid extension, расписание voting для сохранения слабых термов.
