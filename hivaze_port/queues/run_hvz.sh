#!/bin/bash
# Проверка кода hivaze на нашем сервере (решение пользователя 30.11, вместо сети d128): одна сеть по их рецепту
# «click-label» (teacher_hard_label: d 128, 10 эпох, Muon + WSD, батчи до 32 768 кандидатов, холдаут 30 000 лент)
# без 6 входов энкодера траекторий (model_full_noenc, 28 входов). У них такая сеть с энкодером — 0.39648 на val,
# у нас аналог без дистилляции — 0.39243. Ждёт конца run_gen3.sh (PID 2035752). Код — ~/projects/hivaze-repo.
cd ~/projects/hivaze-repo
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12
P=~/projects/AvitoTechMLCUP2026/logs/hv/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
note "hvz: ждём конца run_gen3.sh (PID 2035752)"
while kill -0 2035752 2>/dev/null; do sleep 60; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 4000 ]; do sleep 60; done
m=hvz_click_noenc_s951
note "start $m (код hivaze, teacher_hard_label_noenc, сид 951)"
/usr/bin/time -v uv run --no-sync python scripts/04_train_member.py configs/recipes/teacher_hard_label_noenc.toml \
  --seed 951 --member $m > logs/$m.out 2>&1 || { note "$m упал: $(tail -2 logs/$m.out | tr '\n' ' ')"; exit 1; }
note "done $m: $(grep -ho "kept step.*" artifacts/runs/logs/$m.log | tail -1); $(grep -o "Elapsed.*" logs/$m.out); RSS $(grep -o "Maximum resident.*" logs/$m.out)"
note "hvz: ГОТОВО"
