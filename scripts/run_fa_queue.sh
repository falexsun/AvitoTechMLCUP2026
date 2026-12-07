#!/bin/bash
# Очередь проверки признаков FA Ксении (ветка experiments/ksenia) на полных данных, 07–08.12.
# Контроль — наша сеть hvA_t3_d192_s75 (gen3, d 192, сид 75, 7 ч 20 мин на полном train), она уже в ансамбле.
#  1) признаки FA на val / test (CPU), затем FT0 / FT1: дообучение по фолдам без / с FA (5 фолдов × 3 сида) —
#     параллельно с run_hvz10 (GPU свободна на ~28 ГБ); параллельно — признаки FA на train (CPU).
#  2) после run_hvz10: KD1 — тот же рецепт с нуля + 4 признака FA в --extra, затем ftk как у контроля.
# Журнал — logs/fa/progress.txt.
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
L=logs/fa; P=$L/progress.txt; mkdir -p $L
note() { echo "$(date -u +%H:%M) $*" >> $P; }
D=$(ls -d outputs/models/*_fa_hvA_t3_d192_s75 | tail -1)
FA='fa/v1:fa_cat_recent|fa_cat_old|fa_cat_trend|fa_missing_share'
note "fa: старт, контроль $D"

OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 nice -n 10 uv run python scripts/build_fa_features.py --splits val,test > $L/build_valtest.log 2>&1 \
  || { note "fa: признаки val/test упали: $(tail -2 $L/build_valtest.log | tr '\n' ' ')"; exit 1; }
note "fa: признаки val/test готовы"

( OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 nice -n 10 uv run python scripts/build_fa_features.py --splits train > $L/build_train.log 2>&1 \
    && note "fa: признаки train готовы" || note "fa: признаки train упали: $(tail -2 $L/build_train.log | tr '\n' ' ')" ) &
BT=$!

ft() {  # $1 суффикс, $2 extra-ft (пусто — без)
  local x=(); [ -n "$2" ] && x=(--extra-ft "$2")
  OMP_NUM_THREADS=8 uv run python scripts/finetune_val.py --model-dir $D --folds 5 --seeds 3 --epochs 4 --lr 5e-5 --ema 0.99 \
    --hv-sched "${x[@]}" --suffix $1 > $L/ft_$1.log 2>&1 || { note "fa: ft $1 упал: $(tail -2 $L/ft_$1.log | tr '\n' ' ')"; return 1; }
  note "fa: ft $1: $(grep -ho "OOF дообучения.*" $L/ft_$1.log | tail -1)"
}
[ -e $D/val_scores_fa_control.parquet ] || ft fa_control ""
[ -e $D/val_scores_fa_new.parquet ] || ft fa_new "$FA"

wait $BT
[ -f data/processed/fa/v1/train.parquet ] || { note "fa: нет признаков train — KD1 не запускаю"; note "fa: ГОТОВО"; exit 1; }
while ps -p 30069 > /dev/null 2>&1; do sleep 60; done
while [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -gt 8000 ]; do sleep 60; done
LAST=$(date -u -d "2026-12-08 07:30" +%s)
[ $(date +%s) -gt $LAST ] && { note "fa: KD1 не успевает (старт позже 07:30 UTC 08.12) — не запускаю"; note "fa: ГОТОВО"; exit 0; }
note "fa: start KD1 fa_kd_hvA_t3_new"
/usr/bin/time -v uv run python scripts/fa_retrain.py --model-dir $D --name fa_kd_hvA_t3 > $L/kd1.log 2>&1 \
  || { note "fa: KD1 упал: $(tail -3 $L/kd1.log | tr '\n' ' ')"; exit 1; }
K=$(ls -d outputs/models/*_fa_fa_kd_hvA_t3_new | tail -1)
note "fa: done KD1 $K: $(grep -ho "лучший val NDCG 0\.[0-9]*" $L/kd1.log | tail -1); $(grep -o "Elapsed.*" $L/kd1.log)"
OMP_NUM_THREADS=8 uv run python scripts/finetune_val.py --model-dir $K --folds 5 --seeds 3 --epochs 4 --lr 5e-5 --ema 0.99 \
  --suffix ftk > $L/kd1_ftk.log 2>&1 || note "fa: KD1 ftk упал"
note "fa: KD1 ftk: $(grep -ho "OOF дообучения.*" $L/kd1_ftk.log | tail -1)"
note "fa: ГОТОВО"
