"""Проверить, что данные на месте и читаются (запускать после скачивания на новой машине).

uv run python scripts/check_data.py
"""

from avito_cup.data import impression_files, load_item_embeddings, scan_impressions
from avito_cup.paths import DATA_DIR, SPLITS, sample_submission_path

EXPECTED_FILES = {"train": 512, "val": 64, "test": 64}


def main():
    print(f"DATA_DIR = {DATA_DIR}")
    ok = True
    for split in SPLITS:
        files = impression_files(split)
        emb = load_item_embeddings(split)
        head = scan_impressions(split, n_files=1).head(1).collect()
        status = "OK" if len(files) == EXPECTED_FILES[split] else "MISMATCH"
        ok &= status == "OK"
        print(f"[{status}] {split}: {len(files)} parquet, embeddings {emb.shape}, columns={len(head.columns)}")
    sample = sample_submission_path()
    print(f"[{'OK' if sample.exists() else 'MISSING'}] {sample}")
    raise SystemExit(0 if ok and sample.exists() else 1)


if __name__ == "__main__":
    main()
