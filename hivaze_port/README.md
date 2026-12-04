# Сети кодом hivaze: что нужно, чтобы их воспроизвести

Здесь лежат файлы, которые раньше были только на сервере. 13 из 19 сетей финального ансамбля
`ens19_our6_mix23x5_mix31x4_pl02` (Public 0.39436) обучены кодом открытого решения
[hivaze/avito-personal-ranking-2026](https://github.com/hivaze/avito-personal-ranking-2026) (лицензия MIT,
копия — `LICENSE_hivaze`) с нашими рецептами. Наши 6 сетей обучены нашим кодом (`scripts/train_nn.py`).

## Состав

| Папка | Что | Куда класть |
|---|---|---|
| `configs/recipes/` | наши рецепты: сети click-label без энкодера, учителя hvz4 / mix15 / mix23 / mix31 / mix36 / mix40, ученики d 192 и popularity-light | `hivaze-repo/configs/recipes/` |
| `configs/paths.toml.diff` | имена наших учителей в `[teachers]` | применить к `hivaze-repo/configs/paths.toml` (`git apply`) |
| `scripts/` | дообучение на val без признаков энкодера (`local_finetune_noenc.py`, тег `n2cpv3s3_noenc`) и его входы | `hivaze-repo/scripts/` |
| `queues/` | очереди обучения в том порядке, как шли на сервере | запускать из корня нашего репо |
| `ensembles/` | сборка ансамблей и сабмитов из сетей обоих кодов | запускать из корня нашего репо |

## Порядок

1. `git clone https://github.com/hivaze/avito-personal-ranking-2026 ~/projects/hivaze-repo`, коммит `aeb69b7`;
   `uv sync --no-group lab --no-group figures`; симлинк `artifacts/data/competition` → наш `data/raw/competition`.
2. Их шаги данных: `01_flatten`, `02_build_features` (counts, covisitation, context, exposure, exploration
   `--refit-proxy`). Энкодер траекторий (`03_*`) не строим — все рецепты без его входов (`*_noenc`).
3. Сети click-label без энкодера `hvz_click_noenc_s951–958` (`teacher_hard_label_noenc`): `queues/run_hvz.sh`,
   `run_hvz2.sh`, `run_hvz4.sh`.
4. Учитель mix15 = 8 сетей click-label + наш учитель gen3 (7 наших сетей, переводится в их порядок
   `scripts/teacher_to_hivaze.py`); ученики `hvz_st192_mix15_s961–968`: `run_hvz5.sh`, `run_hvz6.sh`.
5. Учитель mix23 = mix15 + 8 его учеников; ученики `s971–975`: `run_hvz7.sh` (+ `run_hvz9.sh` для s975).
   Ученики popularity-light `hvz_pl192_mix23_s981–984`: `run_hvz8.sh`.
6. Учитель mix31 = mix23 + ученики s971–974 + popularity-light s981–984; ученики `hvz_st192_mix31_s991–994`:
   `run_hvz9.sh`.
7. Каждая сеть после обучения: `local_finetune_noenc.py` (5 фолдов val × 3 сида, OOF на val и среднее на test) и
   `scripts/import_hivaze.py` (перевод скоров в папку модели нашего формата). Это делает функция `student()`
   в очередях.
8. Ансамбль: `ensembles/ens_mix31.sh` — `scripts/ensemble.py --a 1 --val-ft` с z-средним по лентам; у наших сетей
   ветка дообучения целиком (`:1:1`), у сетей hivaze смесь 0.5 дообучение / 0.5 train (`:1:0.5`), у
   popularity-light вес `A / 16` (доля пула 0.2).

`run_hvz10.sh` (учителя mix36 / mix40) подготовлена, но не запускалась (03.12 GPU отдан под другую задачу).
Пути в скриптах — серверные (`~/projects/...`); PID ожидания в начале очередей — от тех запусков, при повторе их убрать.
