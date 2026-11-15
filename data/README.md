# Данные

Данные в git не хранятся (≈20 ГБ). Каждый участник скачивает их сам со страницы
«Данные для участников» соревнования на ODS:

- `competition.zip` (19.2 ГБ) — train / val / test, эмбеддинги, readme, шаблон сабмита;
- `baseline.zip` — уже лежит в `scripts/baselines/`.

Распакуйте так, чтобы получилось:

```text
data/raw/competition/
├── readme.md
├── sample_submission.parquet
├── train/{impressions,item_embeddings}/
├── val/{impressions,item_embeddings}/
└── test/{impressions,item_embeddings}/
```

Если данные лежат в другом месте (внешний диск, сервер) — не копируйте, а укажите путь
в `.env`: `AVITO_DATA_DIR=/mnt/ssd/competition`. Проверка: `make check-data`.

- `interim/` — промежуточные выгрузки (сэмплы, развёрнутые таблицы).
- `processed/` — кэш признаков; имена файлов `<split>_<featureset>_v<N>.parquet`.
