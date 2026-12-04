#!/bin/bash
# Дообучение на val по рецепту hivaze (configs/recipes/finetune.toml: 5 фолдов по пользователям × 3 сида) на 31 доп.
# признаке без 11 признаков энкодера (scripts/local_finetune_noenc.py, тег n2cpv3s3_noenc) — для всех сетей кодом
# hivaze; ~10 мин и 4 ГБ GPU на сеть, идёт параллельно с обучением. Каждая — в папку сети в нашем формате:
# val_scores_ftk (OOF) и test_scores_ft (среднее 15 моделей). Сиды 956–958 — после конца run_hvz4.sh (PID 2538664).
cd ~/projects/hivaze-repo
export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 POLARS_MAX_THREADS=8
P=~/projects/AvitoTechMLCUP2026/logs/hv/progress.txt
note() { echo "$(date -u +%H:%M) $*" >> $P; }
R=artifacts/runs/predictions
ft() {
  m=$1
  if [ ! -f $R/nn_${m}_n2cpv3s3_noenc_test.npy ]; then
    uv run --no-sync python scripts/local_finetune_noenc.py --checkpoint artifacts/runs/checkpoints/$m.pt --member $m \
      > logs/${m}_ftne.out 2>&1 || { note "ft $m упал: $(tail -2 logs/${m}_ftne.out | tr '\n' ' ')"; return; }
  fi
  out=$(ls -d ~/projects/AvitoTechMLCUP2026/outputs/models/*_fa_$m | tail -1)
  (cd ~/projects/AvitoTechMLCUP2026 && uv run python scripts/import_hivaze.py --member $m --out $out \
    --ft-val ~/projects/hivaze-repo/$R/nn_${m}_n2cpv3s3_noenc_val_oof.npy \
    --ft-test ~/projects/hivaze-repo/$R/nn_${m}_n2cpv3s3_noenc_test.npy > logs/hv/import_ft_$m.log 2>&1) \
    || note "import ft $m упал"
  note "ft $m: $(grep -o "val NDCG out of fold.*" logs/${m}_ftne.out | tail -1)"
}
note "hvzft: дообучение без энкодера всех сетей hvz"
for m in hvz_click_noenc_s952 hvz_st192_hvz4_s953 hvz_click_noenc_s954 hvz_click_noenc_s953 hvz_click_noenc_s955 \
         hvz_click_noenc_s951 hvz_st192_hvz4_s952 hvz_st192_hvz4_s951; do ft $m; done
note "hvzft: ждём run_hvz4.sh (PID 2538664) для сидов 956–958"
while kill -0 2538664 2>/dev/null; do sleep 60; done
for s in 956 957 958; do [ -f artifacts/runs/checkpoints/hvz_click_noenc_s$s.pt ] && ft hvz_click_noenc_s$s; done
note "hvzft: ГОТОВО"
