#!/bin/bash
# 08.12 (решение пользователя «запускай все 4 ученика»): на учителе mix48 (46 сетей) —
#  2 ученика popularity-light без энкодера (hvz_pl192_mix48_s1041–1042): в ансамбле 4 таких сети с учителем mix23 —
#    самая заметная добавка (без них val −0.0005), а учитель с тех пор вырос на 4 поколения;
#  2 обычных ученика d 192 (hvz_st_mix48_s1035–1036): в mix48 было 3 вместо 4 (ошибка выбора ширины в run_hvz10).
# Ученик не стартует, если не успевает до 17:00 UTC 08.12. Каждый — дообучение без энкодера на val и импорт.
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
END=$(date -u -d "2026-12-08 17:00" +%s)
PLR=student_poplight_noenc_mix48
[ -f configs/recipes/$PLR.toml ] || sed -e 's/^teacher = ".*"/teacher = "mix48"/' \
  -e '1s/.*/# Наш вариант (08.12): student_popularity_light без энкодера (model popularity_light_noenc), учитель mix48./' \
  configs/recipes/student_poplight_noenc_mix23.toml > configs/recipes/$PLR.toml
grep -q '^teacher = "mix48"' configs/recipes/student_wide_mix48.toml || { note "hvz11: в student_wide_mix48 не mix48 — стоп"; exit 1; }
note "hvz11: учитель mix48 — popularity-light s1041–1042, обычные s1035–1036"
fails=0
for job in "$PLR hvz_pl192_mix48_s1041 1041" "$PLR hvz_pl192_mix48_s1042 1042" \
           "student_wide_mix48 hvz_st_mix48_s1035 1035" "student_wide_mix48 hvz_st_mix48_s1036 1036"; do
  set -- $job
  [ $(( $(date +%s) + 7800 )) -gt $END ] && { note "hvz11: $2 не успевает до 17:00 UTC — стоп"; break; }
  student $1 $2 $3 && fails=0 || { fails=$((fails+1)); [ $fails -ge 2 ] && { note "hvz11: два падения подряд — стоп"; break; }; }
done
note "hvz11: ГОТОВО"
