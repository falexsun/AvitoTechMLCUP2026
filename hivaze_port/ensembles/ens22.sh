#!/bin/bash
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
O=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74 hvA_t3_d192_s75; do O="$O $(d $m):1:1"; done
H=""; for s in 951 952 953 954 955 956 957 958; do H="$H $(d hvz_click_noenc_s$s):1:0.5"; done
for s in 951 952 953; do H="$H $(d hvz_st192_hvz4_s$s):1:0.5"; done
M4=""; for s in 961 962 963 964; do M4="$M4 $(d hvz_st192_mix15_s$s):1:0.5"; done
M5="$M4 $(d hvz_st192_mix15_s965):1:0.5"
run() { echo "$1: $(uv run python scripts/ensemble.py --a 1 --val-ft ${@:2} 2>&1 | grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1)"; }
run "mix15 x4" $M4
run "mix15 x5" $M5
run "все 22" $O $H $M5
echo ГОТОВО
