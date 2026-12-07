#!/bin/bash
# Достройка очереди FA (07.12): признаки train упали на повторах (feed_id, item_id) в train — исправлено в
# build_fa_features.py. Пересобирает признаки train, ждёт конца run_fa_queue.sh (FT0 / FT1) и, если та не запустила
# KD1 (нет признаков train на момент проверки), запускает KD1 и его ftk сама.
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
L=logs/fa; P=$L/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
QPID=${1:?PID run_fa_queue.sh}
D=$(ls -d outputs/models/*_fa_hvA_t3_d192_s75 | tail -1)
if [ ! -f data/processed/fa/v1/train.parquet ]; then
  OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 nice -n 10 uv run python scripts/build_fa_features.py --splits train > $L/build_train2.log 2>&1 \
    || { note "fa: признаки train (повтор) упали: $(tail -2 $L/build_train2.log | tr '\n' ' ')"; exit 1; }
  note "fa: признаки train готовы (повтор, повторы ключей — первая строка)"
fi
while ps -p $QPID > /dev/null 2>&1; do sleep 30; done
grep -q "start KD1" $P && exit 0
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
