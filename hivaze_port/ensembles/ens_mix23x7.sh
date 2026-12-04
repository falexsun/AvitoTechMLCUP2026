#!/bin/bash
# Ученики mix23 s976–977: добавляют ли они что-то пулу и ens19 (только val, без сабмитов).
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
O=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74 hvA_t3_d192_s75; do O="$O $(d $m):1:1"; done
N5=""; for s in 971 972 973 974 975; do N5="$N5 $(d hvz_st192_mix23_s$s):1:0.5"; done
N7="$N5 $(d hvz_st192_mix23_s976):1:0.5 $(d hvz_st192_mix23_s977):1:0.5"
X=""; for s in 991 992 993 994; do X="$X $(d hvz_st192_mix31_s$s):1:0.5"; done
pl() { local P=""; for s in 981 982 983 984; do P="$P $(d hvz_pl192_mix23_s$s):$1:0.5"; done; echo $P; }
v() { grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1; }
e() { uv run python scripts/ensemble.py --a 1 --val-ft "$@" 2>&1 | v; }
echo "пул mix23 x7: $(e $N7)"
echo "ens19 с mix23 x7: $(e $O $N7 $X $(pl 1.0625))"
echo ГОТОВО
