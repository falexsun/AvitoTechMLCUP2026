#!/bin/bash
# Учитель по рецепту hivaze из наших 4 сетей hvz_click_noenc_s951–954 и ученики d 192 на нём (student_wide_hvz4:
# 28 входов без энкодера, 10 эпох на всех лентах train, вес учителя 0.5). Ждёт run_hvz2.sh (PID 2347792).
# После каждой сети — перевод её скоров в наш формат (scripts/import_hivaze.py) для ensemble.py / compare_val.py.
cd ~/projects/hivaze-repo
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12
P=~/projects/AvitoTechMLCUP2026/logs/hv/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
imp() { (cd ~/projects/AvitoTechMLCUP2026 && uv run python scripts/import_hivaze.py --member $1 > logs/hv/import_$1.log 2>&1) \
  || note "import $1 упал"; }
note "hvz3: ждём run_hvz2.sh (PID 2347792)"
while kill -0 2347792 2>/dev/null; do sleep 60; done
ck=""
for s in 951 952 953 954; do
  f=artifacts/runs/checkpoints/hvz_click_noenc_s$s.pt
  [ -f $f ] && ck="$ck $f"
  [ $s != 951 ] && [ -f $f ] && imp hvz_click_noenc_s$s
done
n=$(echo $ck | wc -w)
[ "$n" -ge 2 ] || { note "hvz3: сетей для учителя $n — стоп"; exit 1; }
note "hvz3: учитель из $n сетей"
uv run --no-sync python scripts/05_build_teacher.py dump $ck --out-file artifacts/teachers/dump_hvz4.npy > logs/teacher_hvz4.log 2>&1 \
  && uv run --no-sync python scripts/05_build_teacher.py average configs/recipes/teacher_hvz4.toml >> logs/teacher_hvz4.log 2>&1 \
  || { note "hvz3: учитель упал: $(tail -2 logs/teacher_hvz4.log | tr '\n' ' ')"; exit 1; }
note "hvz3: $(tail -1 logs/teacher_hvz4.log)"
for s in 951 952 953 954; do
  m=hvz_st192_hvz4_s$s
  note "start $m"
  /usr/bin/time -v uv run --no-sync python scripts/04_train_member.py configs/recipes/student_wide_hvz4.toml \
    --seed $s --member $m > logs/$m.out 2>&1 || { note "$m упал: $(tail -2 logs/$m.out | tr '\n' ' ')"; continue; }
  imp $m
  note "done $m: $(grep -ho "kept step.*" artifacts/runs/logs/$m.log | tail -1); $(grep -o "Elapsed.*" logs/$m.out)"
done
note "hvz3: ГОТОВО"
