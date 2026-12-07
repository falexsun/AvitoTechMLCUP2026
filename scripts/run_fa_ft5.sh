#!/bin/bash
# Дообучение по фолдам с расписанием hivaze (--hv-sched) для остальных 5 наших сетей ансамбля (07–08.12).
# На hvA_t3_d192_s75 оно дало OOF 0.39778 против 0.39713 у прежнего ftk — проверяем на всех.
#  - fa_control: --hv-sched без признаков FA — для всех 5;
#  - fa_new: --hv-sched + 4 признака FA в ветке дообучения — только если на hvA_t3_d192_s75 FT1 лучше FT0 на ≥ 0.0003.
# Стартует после учеников run_hvz10 (не тормозит их), параллельно KD1: перед каждой сетью ждёт ≥ 20 ГБ свободной GPU.
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
L=logs/fa; P=$L/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
FA='fa/v1:fa_cat_recent|fa_cat_old|fa_cat_trend|fa_missing_share'
NETS="hvA_t2_s73 hvA_t2_s74 nn_hybrid_e12_hv_kd05_cf_aux_t2 nn_hybrid_e12_hv nn_hybrid_e12_kd05_cf"
d() { ls -d outputs/models/*_fa_$1 | tail -1; }
after() { grep -ho "OOF дообучения.*" $L/ft_$1.log 2>/dev/null | tail -1 | grep -oE "после [0-9.]+" | grep -oE "[0-9.]+$"; }

until grep -q "ft fa_new" $P; do sleep 60; done
c=$(after fa_control); n=$(after fa_new)
USE_FA=$(python3 -c "import sys; c,n=sys.argv[1:]; print(1 if c and n and float(n)-float(c)>=0.0003 else 0)" "$c" "$n")
note "fa5: FT0 $c, FT1 $n — ветка FA на остальных сетях: $([ $USE_FA = 1 ] && echo да || echo нет)"
while ps -p 30069 > /dev/null 2>&1; do sleep 60; done
sleep 1200  # KD1 выходит на постоянную память
LAST=$(date -u -d "2026-12-08 13:00" +%s)
ft() {  # $1 сеть, $2 суффикс, $3 extra-ft
  local D=$(d $1) x=(); [ -n "$3" ] && x=(--extra-ft "$3")
  [ -e $D/val_scores_$2.parquet ] && return 0
  [ $(date +%s) -gt $LAST ] && { note "fa5: $1 $2 — после 13:00 UTC, пропуск"; return 0; }
  while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt 20000 ]; do sleep 60; done
  OMP_NUM_THREADS=8 uv run python scripts/finetune_val.py --model-dir $D --folds 5 --seeds 3 --epochs 4 --lr 5e-5 --ema 0.99 \
    --hv-sched "${x[@]}" --suffix $2 > $L/ft5_$1_$2.log 2>&1 || { note "fa5: $1 $2 упал: $(tail -2 $L/ft5_$1_$2.log | tr '\n' ' ')"; return 1; }
  note "fa5: $1 $2: $(grep -ho "OOF дообучения.*" $L/ft5_$1_$2.log | tail -1 | grep -oE "до [0-9.]+, после [0-9.]+, Δ [^ ]+ ± [0-9.]+")"
}
for m in $NETS; do ft $m fa_control ""; done
[ $USE_FA = 1 ] && for m in $NETS; do ft $m fa_new "$FA"; done
note "fa5: ГОТОВО"
