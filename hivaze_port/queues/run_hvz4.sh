#!/bin/bash
# Вместо 4-го ученика (решение пользователя 30.11): ученики одного учителя ансамблю не добавляют (два ученика: 0.39961 ->
# 0.39960), а новые сиды click-label добавляли (+0.0011 от сидов 952–954). Ждёт ученика hvz_st192_hvz4_s953
# (процесс time PID 2510736; его очередь run_hvz3.sh остановлена), переводит его скоры в наш формат, затем сиды
# 955–958 рецепта teacher_hard_label_noenc (по ~1 ч 41 мин), каждый сразу в наш формат.
cd ~/projects/hivaze-repo
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12
P=~/projects/AvitoTechMLCUP2026/logs/hv/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
imp() { (cd ~/projects/AvitoTechMLCUP2026 && uv run python scripts/import_hivaze.py --member $1 > logs/hv/import_$1.log 2>&1) \
  || note "import $1 упал"; }
note "hvz4: ждём ученика hvz_st192_hvz4_s953 (PID 2510736)"
while kill -0 2510736 2>/dev/null; do sleep 30; done
m=hvz_st192_hvz4_s953
if [ -f artifacts/runs/predictions/nn_${m}_trainonly_test.npy ]; then
  imp $m
  note "done $m: $(grep -ho "kept step.*" artifacts/runs/logs/$m.log | tail -1); $(grep -o "Elapsed.*" logs/$m.out)"
else
  note "$m: нет предсказаний — $(tail -2 logs/$m.out | tr '\n' ' ')"
fi
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 4000 ]; do sleep 30; done
for s in 955 956 957 958; do
  m=hvz_click_noenc_s$s
  note "start $m"
  /usr/bin/time -v uv run --no-sync python scripts/04_train_member.py configs/recipes/teacher_hard_label_noenc.toml \
    --seed $s --member $m > logs/$m.out 2>&1 || { note "$m упал: $(tail -2 logs/$m.out | tr '\n' ' ')"; continue; }
  imp $m
  note "done $m: $(grep -ho "kept step.*" artifacts/runs/logs/$m.log | tail -1)"
done
note "hvz4: ГОТОВО"
