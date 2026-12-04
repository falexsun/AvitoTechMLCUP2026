#!/bin/bash
# Сети hivaze click-label (код hivaze, teacher_hard_label_noenc) сиды 952–954 — к сид 951 (val 0.39416, 1 ч 42 мин):
# четыре члена для учителя по их рецепту (у них 4 таких члена входят в учителя из 11).
cd ~/projects/hivaze-repo
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12
P=~/projects/AvitoTechMLCUP2026/logs/hv/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
for s in 952 953 954; do
  m=hvz_click_noenc_s$s
  note "start $m"
  /usr/bin/time -v uv run --no-sync python scripts/04_train_member.py configs/recipes/teacher_hard_label_noenc.toml \
    --seed $s --member $m > logs/$m.out 2>&1 || { note "$m упал: $(tail -2 logs/$m.out | tr '\n' ' ')"; continue; }
  note "done $m: $(grep -ho "kept step.*" artifacts/runs/logs/$m.log | tail -1)"
done
note "hvz2: ГОТОВО"
