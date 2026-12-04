#!/bin/bash
# Учитель третьего поколения mix31 (02.12): mix23 + 4 его ученика (s971–974) + 4 ученика popularity-light (s981–984).
# Если dump popularity-light упадёт — учитель без них (блок dump_mix23pl4 убирается из рецепта, отметка в progress).
# На mix31 — 4 ученика d 192 (student_wide_mix31), сиды 991–994; затем ещё 4 ученика mix23, сиды 975–978.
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
L=logs/teacher_mix31.log
note "hvz9: dump учеников mix23 971–974"
uv run --no-sync python scripts/05_build_teacher.py dump $C/hvz_st192_mix23_s97{1,2,3,4}.pt \
  --out-file artifacts/teachers/dump_mix23st4.npy > $L 2>&1 || { note "hvz9: dump mix23st4 упал: $(tail -2 $L | tr "\n" " ")"; exit 1; }
note "hvz9: dump popularity-light 981–984"
if ! uv run --no-sync python scripts/05_build_teacher.py dump $C/hvz_pl192_mix23_s98{1,2,3,4}.pt \
  --out-file artifacts/teachers/dump_mix23pl4.npy >> $L 2>&1; then
  note "hvz9: dump popularity-light упал ($(tail -1 $L)) — учитель mix31 без них (27 сетей)"
  python3 - <<"PY"
import re; p = "configs/recipes/teacher_mix31.toml"; s = open(p).read()
open(p, "w").write(re.sub(r"\n\[\[dumps\]\]\nfile = \"dump_mix23pl4\"\n[^\n]*\n", "\n", s))
PY
fi
uv run --no-sync python scripts/05_build_teacher.py average configs/recipes/teacher_mix31.toml >> $L 2>&1 \
  || { note "hvz9: учитель упал: $(tail -2 $L | tr "\n" " ")"; exit 1; }
note "hvz9: $(tail -1 $L)"
fail=0
for s in 991 992 993 994; do
  student student_wide_mix31 hvz_st192_mix31_s$s $s && fail=0 || { fail=$((fail+1)); [ $fail -ge 2 ] && { note "hvz9: два падения подряд — стоп"; exit 1; }; }
done
for s in 975 976 977 978; do
  student student_wide_mix23 hvz_st192_mix23_s$s $s && fail=0 || { fail=$((fail+1)); [ $fail -ge 2 ] && { note "hvz9: два падения подряд — стоп"; exit 1; }; }
done
note "hvz9: ГОТОВО"
