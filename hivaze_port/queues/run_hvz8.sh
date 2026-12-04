#!/bin/bash
# Ученики popularity-light без энкодера (решение пользователя 02.12): рецепт hivaze student_popularity_light без 8
# входов популярности и без 6 входов энкодера — 21 вход (ctx_* ×20 + xp_imp_c50), d 192. У hivaze пул из 4 таких
# учеников с весом 0.2 дал +0.0005 на Public при минусе на val (входы популярности на val свежие, на test — старые).
# Учитель читается при старте из logs/hv/hvz8_teacher (mix15 или mix23), по умолчанию mix15. Ждёт run_hvz7.sh.
cd ~/projects/hivaze-repo
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12
P=~/projects/AvitoTechMLCUP2026/logs/hv/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
R=artifacts/runs/predictions
imp() { (cd ~/projects/AvitoTechMLCUP2026 && uv run python scripts/import_hivaze.py --member $1 "${@:2}" \
  > logs/hv/import_$1.log 2>&1) || note "import $1 упал"; }
note "hvz8: ждём run_hvz7.sh (PID 2882642)"
while kill -0 2882642 2>/dev/null; do sleep 60; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 8000 ]; do sleep 60; done
T=$(cat ~/projects/AvitoTechMLCUP2026/logs/hv/hvz8_teacher 2>/dev/null || echo mix15)
case $T in mix15|mix23) ;; *) note "hvz8: неизвестный учитель $T — беру mix15"; T=mix15;; esac
note "hvz8: ученики popularity-light без энкодера, учитель $T, сиды 981–984"
fails=0
for s in 981 982 983 984; do
  m=hvz_pl192_${T}_s$s
  note "start $m"
  /usr/bin/time -v uv run --no-sync python scripts/04_train_member.py configs/recipes/student_poplight_noenc_$T.toml \
    --seed $s --member $m > logs/$m.out 2>&1 || { note "$m упал: $(tail -2 logs/$m.out | tr n  )";
    fails=$((fails+1)); [ $fails -ge 2 ] && { note "hvz8: два падения подряд — стоп"; exit 1; }; continue; }
  fails=0
  note "done $m: $(grep -ho "kept step.*" artifacts/runs/logs/$m.log | tail -1); $(grep -o "Elapsed.*" logs/$m.out)"
  OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 uv run --no-sync python scripts/local_finetune_noenc.py \
    --checkpoint artifacts/runs/checkpoints/$m.pt --member $m > logs/${m}_ftne.out 2>&1 \
    || note "ft $m упал: $(tail -2 logs/${m}_ftne.out | tr n  )"
  if [ -f $R/nn_${m}_n2cpv3s3_noenc_test.npy ]; then
    imp $m --ft-val ~/projects/hivaze-repo/$R/nn_${m}_n2cpv3s3_noenc_val_oof.npy \
      --ft-test ~/projects/hivaze-repo/$R/nn_${m}_n2cpv3s3_noenc_test.npy
  else
    imp $m
  fi
  note "ft $m: $(grep -o "val NDCG out of fold.*" logs/${m}_ftne.out | tail -1)"
done
note "hvz8: ГОТОВО"
