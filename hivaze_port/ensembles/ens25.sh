#!/bin/bash
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
until grep -qE "ft hvz_st192_mix15_s968|s968 упал|hvz6: ГОТОВО" logs/hv/progress.txt; do sleep 60; done
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
[ -n "$(d hvz_st192_mix15_s968)" ] || { echo "нет папки s968"; echo ГОТОВО; exit 1; }
O=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74 hvA_t3_d192_s75; do O="$O $(d $m):1:1"; done
H=""; for s in 951 952 953 954 955 956 957 958; do H="$H $(d hvz_click_noenc_s$s):1:0.5"; done
for s in 951 952 953; do H="$H $(d hvz_st192_hvz4_s$s):1:0.5"; done
M=""; for s in 961 962 963 964 965 966 967 968; do M="$M $(d hvz_st192_mix15_s$s):1:0.5"; done
run() { echo "$1: $(uv run python scripts/ensemble.py --a 1 --val-ft ${@:2} 2>&1 | grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1)"; }
run "mix15 x8" $M
run "наши 6 + mix15 x8" $O $M
echo "все 25 + сабмит: $(uv run python scripts/ensemble.py --a 1 --val-ft --name ens25_our6_hvz19_ft05 $O $H $M 2>&1 | grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1)"
uv run python scripts/validate_submission.py outputs/submissions/ens25_our6_hvz19_ft05.parquet 2>&1 | tail -1
uv run python -c "
import polars as pl, numpy as np
a=pl.read_parquet(\"outputs/submissions/ens21_our6_hvz15_ft05.parquet\"); b=pl.read_parquet(\"outputs/submissions/ens25_our6_hvz19_ft05.parquet\")
j=a.join(b,on=[\"feed_id\",\"item_id\"]); print(\"корр. с ens21_ft05:\", len(j), round(np.corrcoef(j[\"score\"],j[\"score_right\"])[0,1],4))
" 2>&1 | tail -1
echo ГОТОВО
