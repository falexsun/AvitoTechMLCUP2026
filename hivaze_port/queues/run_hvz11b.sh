#!/bin/bash
# 08.12 (решение пользователя «Yes, the third one»): после run_hvz11 (2 popularity-light на mix48) — третий ученик,
# обычный d 192 на mix48 `hvz_st_mix48_s1035`, с ограничителем позже 17:00 UTC: не стартует позже 17:20 UTC
# (конец до ~19:30 UTC = 00:30 по UTC+5, сабмиты до 20:59 UTC). Четвёртый (s1036) не ставим — не успеть собрать и отправить.
cd ~/projects/hivaze-repo
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12
P=~/projects/AvitoTechMLCUP2026/logs/hv/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
R=artifacts/runs/predictions
C=artifacts/runs/checkpoints
imp() { (cd ~/projects/AvitoTechMLCUP2026 && uv run python scripts/import_hivaze.py --member $1 "${@:2}" \
  > logs/hv/import_$1.log 2>&1) || note "import $1 упал"; }
student() {  # $1 рецепт, $2 имя сети, $3 сид
  local m=$2
  note "start $m"
  /usr/bin/time -v uv run --no-sync python scripts/04_train_member.py configs/recipes/$1.toml \
    --seed $3 --member $m > logs/$m.out 2>&1 || { note "$m упал: $(tail -2 logs/$m.out | tr "\n" " ")"; return 1; }
  note "done $m: $(grep -ho "kept step.*" artifacts/runs/logs/$m.log | tail -1); $(grep -o "Elapsed.*" logs/$m.out)"
  OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 uv run --no-sync python scripts/local_finetune_noenc.py \
    --checkpoint $C/$m.pt --member $m > logs/${m}_ftne.out 2>&1 \
    || note "ft $m упал: $(tail -2 logs/${m}_ftne.out | tr "\n" " ")"
  if [ -f $R/nn_${m}_n2cpv3s3_noenc_test.npy ]; then
    imp $m --ft-val ~/projects/hivaze-repo/$R/nn_${m}_n2cpv3s3_noenc_val_oof.npy \
      --ft-test ~/projects/hivaze-repo/$R/nn_${m}_n2cpv3s3_noenc_test.npy
  else
    imp $m
  fi
  note "ft $m: $(grep -o "val NDCG out of fold.*" logs/${m}_ftne.out | tail -1)"
}
until grep -q "hvz11: ГОТОВО" $P; do sleep 60; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 8000 ]; do sleep 30; done
LAST=$(date -u -d "2026-12-08 17:20" +%s)
grep -q "start hvz_st_mix48_s1035" $P && { note "hvz11b: s1035 уже запускала run_hvz11"; exit 0; }
[ $(date +%s) -gt $LAST ] && { note "hvz11b: s1035 не успевает (старт позже 17:20 UTC) — не запускаю"; note "hvz11b: ГОТОВО"; exit 0; }
student student_wide_mix48 hvz_st_mix48_s1035 1035
note "hvz11b: ГОТОВО"
