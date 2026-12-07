#!/bin/bash
# Промежуточная проверка на val (без сабмитов): ансамбли с учениками mix40 и mix44, какие поколения оставлять.
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=8 POLARS_MAX_THREADS=8
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
O=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74 hvA_t3_d192_s75; do O="$O $(d $m):1:1"; done
X=""; for s in 991 992 993 994; do X="$X $(d hvz_st192_mix31_s$s):1:0.5"; done
Y4=""; for s in 1001 1002 1003; do Y4="$Y4 $(d hvz_st192_mix36_s$s):1:0.5"; done; Y4="$Y4 $(d hvz_st256_mix36_s1004):1:0.5"
F=""; for s in 1012 1013 1014; do F="$F $(d hvz_st_mix40_s$s):1:0.5"; done
G=""; for s in 1022 1023 1024; do G="$G $(d hvz_st_mix44_s$s):1:0.5"; done
F2="$(d hvz_st_mix40_s1012):1:0.5 $(d hvz_st_mix40_s1013):1:0.5"
G2="$(d hvz_st_mix44_s1023):1:0.5 $(d hvz_st_mix44_s1024):1:0.5"
pl() { local P=""; for s in 981 982 983 984; do P="$P $(d hvz_pl192_mix23_s$s):$1:0.5"; done; echo $P; }
v() { grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1; }
e() { nice -n 19 uv run python scripts/ensemble.py --a 1 --val-ft "$@" 2>&1 | v; }
echo "пул mix40 x3: $(e $F)"
echo "пул mix44 x3: $(e $G)"
echo "ens18 (Public 0.39467): $(e $O $X $Y4 $(pl 0.875))"
echo "наши 6 + mix31 x4 + mix36 x4 + mix40 x3 + mix44 x3 + pl: $(e $O $X $Y4 $F $G $(pl 1.25))"
echo "наши 6 + mix36 x4 + mix40 x3 + mix44 x3 + pl: $(e $O $Y4 $F $G $(pl 1.0))"
echo "наши 6 + mix36 x4 + mix40 x2 + mix44 x2 + pl (без s1014, s1022): $(e $O $Y4 $F2 $G2 $(pl 0.875))"
echo "наши 6 + mix40 x3 + mix44 x3 + pl: $(e $O $F $G $(pl 0.75))"
echo ГОТОВО
