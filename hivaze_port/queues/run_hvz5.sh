#!/bin/bash
# Большой разнородный учитель (решение пользователя 01.12): центрированное среднее train-скоров 8 сетей hvz click-label
# (s951–958) и нашего учителя gen3 (7 наших сетей: S, H, шаг 4, _t2, s72–74; переведён в их порядок
# scripts/teacher_to_hivaze.py, группа dump_our_gen3, шкала ×1.076) — 15 членов, рецепт teacher_mix15.toml.
# На нём 4 ученика d 192 (student_wide_mix15: их student_wide без энкодера, вес учителя 0.5), сиды 961–964; каждый —
# в наш формат и дообучение на val (31 признак без энкодера). Ждёт run_hvz4.sh (PID 2538664).
cd ~/projects/hivaze-repo
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12
P=~/projects/AvitoTechMLCUP2026/logs/hv/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
R=artifacts/runs/predictions
imp() { (cd ~/projects/AvitoTechMLCUP2026 && uv run python scripts/import_hivaze.py --member $1 "${@:2}" \
  > logs/hv/import_$1.log 2>&1) || note "import $1 упал"; }
note "hvz5: ждём run_hvz4.sh (PID 2538664)"
while kill -0 2538664 2>/dev/null; do sleep 60; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 12000 ]; do sleep 30; done
ck=""; for s in 955 956 957 958; do ck="$ck artifacts/runs/checkpoints/hvz_click_noenc_s$s.pt"; done
for f in $ck; do [ -f $f ] || { note "hvz5: нет $f — стоп"; exit 1; }; done
note "hvz5: dump сетей 955–958"
uv run --no-sync python scripts/05_build_teacher.py dump $ck --out-file artifacts/teachers/dump_hvz5558.npy > logs/teacher_mix15.log 2>&1 \
  && uv run --no-sync python scripts/05_build_teacher.py average configs/recipes/teacher_mix15.toml >> logs/teacher_mix15.log 2>&1 \
  || { note "hvz5: учитель упал: $(tail -2 logs/teacher_mix15.log | tr '\n' ' ')"; exit 1; }
note "hvz5: $(tail -1 logs/teacher_mix15.log)"
for s in 961 962 963 964; do
  m=hvz_st192_mix15_s$s
  note "start $m"
  /usr/bin/time -v uv run --no-sync python scripts/04_train_member.py configs/recipes/student_wide_mix15.toml \
    --seed $s --member $m > logs/$m.out 2>&1 || { note "$m упал: $(tail -2 logs/$m.out | tr '\n' ' ')"; continue; }
  note "done $m: $(grep -ho "kept step.*" artifacts/runs/logs/$m.log | tail -1); $(grep -o "Elapsed.*" logs/$m.out)"
  OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 uv run --no-sync python scripts/local_finetune_noenc.py \
    --checkpoint artifacts/runs/checkpoints/$m.pt --member $m > logs/${m}_ftne.out 2>&1 \
    || note "ft $m упал: $(tail -2 logs/${m}_ftne.out | tr '\n' ' ')"
  if [ -f $R/nn_${m}_n2cpv3s3_noenc_test.npy ]; then
    imp $m --ft-val ~/projects/hivaze-repo/$R/nn_${m}_n2cpv3s3_noenc_val_oof.npy \
      --ft-test ~/projects/hivaze-repo/$R/nn_${m}_n2cpv3s3_noenc_test.npy
  else
    imp $m
  fi
  note "ft $m: $(grep -o "val NDCG out of fold.*" logs/${m}_ftne.out | tail -1)"
done
note "hvz5: ГОТОВО"
