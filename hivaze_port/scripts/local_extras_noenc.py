"""Local (AvitoTechMLCUP2026): the 31 fine-tune extras without the 11 encoder ones (pre_*), val and test.

Writes into data.feature_cache only the arrays that are not there yet; the 17 already built for the train stage
(ctx_nd_*, it_hist_all_luo, it_hist_et1-4_luo, seq_cv_invd20, seq_cv_pop) are the same arrays (finetune_extras.py).

    uv run --no-sync python scripts/local_extras_noenc.py
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time  # noqa: E402

from avito_ranker.features import feed_context, item_counts  # noqa: E402
from avito_ranker.features.finetune_extras import count_columns, covisitation_columns, history_matches  # noqa: E402
from avito_ranker.features.names import FINETUNE_EXTRAS  # noqa: E402
from avito_ranker.features.store import load_input, save_inputs, set_threads  # noqa: E402
from avito_ranker.paths import path  # noqa: E402

EXTRAS_NOENC = tuple(n for n in FINETUNE_EXTRAS if not n.startswith("pre_"))


def main() -> None:
    set_threads(12)
    out = path("data.feature_cache")
    t0 = time.time()
    tables = item_counts.load_count_tables()
    print(f"count tables {time.time() - t0:.0f} s", flush=True)
    for split in ("val", "test"):
        have = {p.stem for p in (out / split).glob("*.npy")}
        cols = {"centrality": feed_context.base_similarity(split)["centrality"]}
        cols.update(count_columns(split, tables))
        covis = {n: load_input(split, n, mmap=False) for n in ("seq_cv_invd20", "seq_cv_pop")}
        cols.update(covisitation_columns(split, covis))
        cols.update(history_matches(split))
        new = {n: cols[n] for n in EXTRAS_NOENC if n in cols and n not in have}
        missing = [n for n in EXTRAS_NOENC if n not in have and n not in new]
        if missing:
            raise ValueError(f"{split}: not built {missing}")
        names = save_inputs(out, split, new)
        print(f"{split}: wrote {len(names)} {names}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
