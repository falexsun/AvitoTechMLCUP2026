#!/usr/bin/env bash
# Из корня актуального AvitoTechMLCUP2026. Существующие модели не изменяем.
set -euo pipefail
mode=${1:-}; shift || true
FA_EXTRA=${FA_EXTRA:-'fa/v1:fa_cat_recent|fa_cat_old|fa_cat_trend|fa_missing_share'}
case "$mode" in
  smoke) uv run python scripts/build_fa_features.py --splits val --limit-files 1 --out fa/smoke ;;
  build-val) uv run python scripts/build_fa_features.py --splits val,test ;;
  build-train) uv run python scripts/build_fa_features.py --splits train ;;
  build-all) uv run python scripts/build_fa_features.py --splits val,test,train ;;
  build-v1)
    for split in train val test; do uv run python scripts/build_features.py --split "$split" --version v1 --workers "${CACHE_WORKERS:-4}"; done ;;
  kd|kd-pair|kd-dry)
    model=${1:?Укажите папку исходной модели коллеги}; shift
    args=(--model-dir "$model" --features "$FA_EXTRA")
    [[ "$mode" != kd-pair ]] || args+=(--mode pair)
    [[ "$mode" != kd-dry ]] || args+=(--dry-run)
    uv run python scripts/fa_retrain.py "${args[@]}" "$@" ;;
  ft)
    model=${1:?Укажите папку исходной модели коллеги}; shift
    if [[ $# -ne 0 ]]; then echo 'FT: параметры через переменные окружения, см. отчёт' >&2; exit 2; fi
    # Защита от случайной перезаписи предыдущих прогонов.
    for suffix in fa_control fa_new; do
      for split in val test; do
        [[ ! -e "$model/${split}_scores_${suffix}.parquet" ]] || { echo "Уже существует $model/${split}_scores_${suffix}.parquet" >&2; exit 2; }
      done
    done
    uv run python -c 'import torch; assert torch.cuda.is_available(), "CUDA недоступна"'
    args=(--model-dir "$model" --folds 5 --seeds "${FT_SEEDS:-1}" --epochs 4 --lr 5e-5 --ema 0.99 --hv-sched)
    old=(); if [[ -n ${FT_BASE_EXTRA:-} ]]; then old=(--extra-ft "$FT_BASE_EXTRA"); fi
    uv run python scripts/finetune_val.py "${args[@]}" "${old[@]}" --suffix fa_control
    uv run python scripts/finetune_val.py "${args[@]}" --extra-ft "${FT_BASE_EXTRA:+$FT_BASE_EXTRA,}$FA_EXTRA" --suffix fa_new ;;
  cb) uv run python scripts/train_catboost.py --config configs/exp/fa_cb05_trend_quality.yaml --predict ;;
  *) echo 'Usage: bash scripts/run_fa_server.sh smoke|build-val|build-train|build-all|build-v1|kd-dry MODEL_DIR|kd MODEL_DIR|kd-pair MODEL_DIR|ft MODEL_DIR|cb' >&2; exit 2 ;;
esac
