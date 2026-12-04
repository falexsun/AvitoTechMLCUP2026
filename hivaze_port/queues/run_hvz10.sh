#!/bin/bash
# Учитель четвёртого поколения mix36 (03.12): mix31 + 4 его ученика (s991–994) + ученик mix23 s975; на Public ens19 0.39436.
# На mix36 — 4 ученика d 192 (student_wide_mix36), сиды 1001–1004. Затем учитель пятого поколения mix40 = mix36 + эти 4,
# на нём 4 ученика, сиды 1011–1014. Каждый — дообучение без энкодера на val и импорт в наш формат.
# Стартует, когда на GPU занято < 8 ГБ.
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
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 8000 ]; do sleep 30; done
teacher() {  # $1 имя учителя, $2 имя dump, остальное — чекпоинты
  local L=logs/teacher_$1.log
  note "hvz10: dump ${@:3}"
  uv run --no-sync python scripts/05_build_teacher.py dump "${@:3}" --out-file artifacts/teachers/$2.npy > $L 2>&1 \
    || { note "hvz10: dump $2 упал: $(tail -2 $L | tr "\n" " ")"; exit 1; }
  uv run --no-sync python scripts/05_build_teacher.py average configs/recipes/teacher_$1.toml >> $L 2>&1 \
    || { note "hvz10: учитель $1 упал: $(tail -2 $L | tr "\n" " ")"; exit 1; }
  note "hvz10: $(tail -1 $L)"
}
gen() {  # $1 рецепт ученика, $2 префикс имени, остальное — сиды
  local fail=0
  for s in "${@:3}"; do
    student $1 $2$s $s && fail=0 || { fail=$((fail+1)); [ $fail -ge 2 ] && { note "hvz10: два падения подряд — стоп"; exit 1; }; }
  done
}
teacher mix36 dump_gen4st5 $C/hvz_st192_mix31_s99{1,2,3,4}.pt $C/hvz_st192_mix23_s975.pt
gen student_wide_mix36 hvz_st192_mix36_s 1001 1002 1003 1004
teacher mix40 dump_mix36st4 $C/hvz_st192_mix36_s100{1,2,3,4}.pt
gen student_wide_mix40 hvz_st192_mix40_s 1011 1012 1013 1014
note "hvz10: ГОТОВО"
