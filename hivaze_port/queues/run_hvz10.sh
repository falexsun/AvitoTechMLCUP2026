#!/bin/bash
# Поколения учителей 4–7 (07.12): mix36 = mix31 + 4 его ученика (s991–994) + ученик mix23 s975 (на Public ens19 0.39436).
# На mix36 — 3 ученика d 192 (s1001–1003) и проба ширины: ученик d 256 (model_full_noenc_d256, s1004). Если после
# дообучения он лучше среднего трёх d 192 на ≥ 0.0005 — следующие поколения учим d 256, иначе d 192.
# Дальше mix40 = mix36 + его ученики (s1011–1014), mix44 = mix40 + его ученики (s1021–1024), mix48 (s1031–1034).
# Ученик не стартует, если не успевает закончиться до 17:00 UTC 08.12 (20:00 МСК; сабмиты до 23:59 МСК).
# Каждый — дообучение без энкодера на val и импорт в наш формат.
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
teacher() {  # $1 имя учителя, $2 имя dump, остальное — чекпоинты
  local L=logs/teacher_$1.log
  note "hvz10: dump $2 ($(($# - 2)) сетей)"
  uv run --no-sync python scripts/05_build_teacher.py dump "${@:3}" --out-file artifacts/teachers/$2.npy > $L 2>&1 \
    || { note "hvz10: dump $2 упал: $(tail -2 $L | tr "\n" " ")"; exit 1; }
  uv run --no-sync python scripts/05_build_teacher.py average configs/recipes/teacher_$1.toml >> $L 2>&1 \
    || { note "hvz10: учитель $1 упал: $(tail -2 $L | tr "\n" " ")"; exit 1; }
  note "hvz10: $(tail -1 $L)"
}
mkteacher() {  # $1 новый учитель, $2 прежний, $3 имя dump, остальное — сети-ученики (берутся те, у кого есть чекпоинт)
  local new=$1 prev=$2 dump=$3; shift 3
  local names=() m
  for m in "$@"; do [ -f $C/$m.pt ] && names+=($m); done
  [ ${#names[@]} -eq 0 ] && { note "hvz10: нет учеников для $new — стоп"; exit 1; }
  { echo "# Наш учитель (07.12): $prev + ${#names[@]} его учеников; создан run_hvz10.sh."
    sed -e "/^#/d" -e "s/^name = \"$prev\"/name = \"$new\"/" configs/recipes/teacher_$prev.toml
    printf "\n[[dumps]]\nfile = \"%s\"\nmembers = [%s]\n" $dump "$(printf "\"%s\", " "${names[@]}" | sed "s/, $//")"
  } > configs/recipes/teacher_$new.toml
  grep -q "^$new = " configs/paths.toml || sed -i "/^$prev = /a $new = \"artifacts/teachers/teacher_$new.npy\"   # наш учитель (07.12): $prev + ${#names[@]} его учеников" configs/paths.toml
  teacher $new $dump $(for m in "${names[@]}"; do echo $C/$m.pt; done)
}
recipe() {  # $1 учитель, $2 ширина -> имя рецепта ученика (файл создаётся из student_wide_mix31)
  local r=student_wide_$1
  [ $2 = 256 ] && r=${r}_d256
  if [ ! -f configs/recipes/$r.toml ]; then
    sed -e "s/^teacher = \".*\"/teacher = \"$1\"/" -e "1s/.*/# Наш вариант (07.12): student_wide без энкодера, d $2, учитель $1./" \
      configs/recipes/student_wide_mix31.toml > configs/recipes/$r.toml
    [ $2 = 256 ] && sed -i "s/^model = \"full_noenc\"/model = \"full_noenc_d256\"/" configs/recipes/$r.toml
  fi
  echo $r
}
gen() {  # $1 рецепт ученика, $2 префикс имени, $3 ширина, остальное — сиды
  local fail=0 s need=7800
  [ $3 = 256 ] && need=11400
  for s in "${@:4}"; do
    [ $(( $(date +%s) + need )) -gt $END ] && { note "hvz10: $2$s не успевает до 17:00 UTC 08.12 — стоп"; note "hvz10: ГОТОВО"; exit 0; }
    student $1 $2$s $s && fail=0 || { fail=$((fail+1)); [ $fail -ge 2 ] && { note "hvz10: два падения подряд — стоп"; exit 1; }; }
  done
}
oof() { grep -o "out of fold: [0-9.]*" logs/$1_ftne.out 2>/dev/null | tail -1 | grep -o "[0-9.]*$"; }

teacher mix36 dump_gen4st5 $C/hvz_st192_mix31_s99{1,2,3,4}.pt $C/hvz_st192_mix23_s975.pt
gen student_wide_mix36 hvz_st192_mix36_s 192 1001 1002 1003
gen $(recipe mix36 256) hvz_st256_mix36_s 256 1004
W=$(python3 -c "
import sys
a = [float(x) for x in sys.argv[1:4] if x]
b = sys.argv[4] if len(sys.argv) > 4 else 
print(256 if a and b and float(b) - sum(a) / len(a) >= 0.0005 else 192)
" "$(oof hvz_st192_mix36_s1001)" "$(oof hvz_st192_mix36_s1002)" "$(oof hvz_st192_mix36_s1003)" "$(oof hvz_st256_mix36_s1004)")
note "hvz10: проба ширины — d 256 $(oof hvz_st256_mix36_s1004), d 192 $(oof hvz_st192_mix36_s1001) / $(oof hvz_st192_mix36_s1002) / $(oof hvz_st192_mix36_s1003) — дальше d $W"
mkteacher mix40 mix36 dump_mix36st4 hvz_st192_mix36_s1001 hvz_st192_mix36_s1002 hvz_st192_mix36_s1003 hvz_st256_mix36_s1004
gen $(recipe mix40 $W) hvz_st${W}_mix40_s $W 1011 1012 1013 1014
mkteacher mix44 mix40 dump_mix40st4 hvz_st${W}_mix40_s1011 hvz_st${W}_mix40_s1012 hvz_st${W}_mix40_s1013 hvz_st${W}_mix40_s1014
gen $(recipe mix44 $W) hvz_st${W}_mix44_s $W 1021 1022 1023 1024
mkteacher mix48 mix44 dump_mix44st4 hvz_st${W}_mix44_s1021 hvz_st${W}_mix44_s1022 hvz_st${W}_mix44_s1023 hvz_st${W}_mix44_s1024
gen $(recipe mix48 $W) hvz_st${W}_mix48_s $W 1031 1032 1033 1034
note "hvz10: ГОТОВО"
