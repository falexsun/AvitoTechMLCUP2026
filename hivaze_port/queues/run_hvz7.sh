#!/bin/bash
# Учитель второго поколения mix23 (01.12): mix15 (8 сетей hvz + наш gen3) + 8 его учеников hvz_st192_mix15_s961–968
# (dump учеников — группа dump_mix15st8). На нём 4 ученика d 192 (student_wide_mix23), сиды 971–974; каждый — в наш
# формат и дообучение на val. Ждёт run_hvz6.sh (PID 2881465).
cd ~/projects/hivaze-repo
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12
P=~/projects/AvitoTechMLCUP2026/logs/hv/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
R=artifacts/runs/predictions
imp() { (cd ~/projects/AvitoTechMLCUP2026 && uv run python scripts/import_hivaze.py --member $1 "${@:2}" \
  > logs/hv/import_$1.log 2>&1) || note "import $1 упал"; }
note "hvz7: ждём run_hvz6.sh (PID 2881465)"
while kill -0 2881465 2>/dev/null; do sleep 60; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 12000 ]; do sleep 30; done
ck=""; for s in 961 962 963 964 965 966 967 968; do ck="$ck artifacts/runs/checkpoints/hvz_st192_mix15_s$s.pt"; done
for f in $ck; do [ -f $f ] || { note "hvz7: нет $f — стоп"; exit 1; }; done
note "hvz7: dump учеников mix15 961–968"
uv run --no-sync python scripts/05_build_teacher.py dump $ck --out-file artifacts/teachers/dump_mix15st8.npy > logs/teacher_mix23.log 2>&1 \
  && uv run --no-sync python scripts/05_build_teacher.py average configs/recipes/teacher_mix23.toml >> logs/teacher_mix23.log 2>&1 \
  || { note "hvz7: учитель упал: $(tail -2 logs/teacher_mix23.log | tr '\n' ' ')"; exit 1; }
note "hvz7: $(tail -1 logs/teacher_mix23.log)"
for s in 971 972 973 974; do
  m=hvz_st192_mix23_s$s
  note "start $m"
  /usr/bin/time -v uv run --no-sync python scripts/04_train_member.py configs/recipes/student_wide_mix23.toml \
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
note "hvz7: ГОТОВО"
