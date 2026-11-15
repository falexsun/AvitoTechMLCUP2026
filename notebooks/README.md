# Ноутбуки

Имя: `NN-инициалы-тема.ipynb`, например `01-fa-eda.ipynb`, `02-xy-history-features.ipynb`.

- Выводы ячеек не коммитятся (`nbstripout` в pre-commit) — коммитим только код.
- В первой ячейке:

```python
%load_ext autoreload
%autoreload 2
from avito_cup.data import scan_impressions, explode_candidates, load_item_embeddings
from avito_cup.metrics import evaluate
```

- Повторно используемый код переносим в `src/avito_cup/`.
- Ядро: `.venv` проекта (`make notebook`).
