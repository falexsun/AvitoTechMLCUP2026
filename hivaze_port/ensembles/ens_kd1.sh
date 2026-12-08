#!/bin/bash
# 08.12: KD1 (наш рецепт hvA_t3_d192_s75 + 4 признака FA Ксении, с нуля на полном train) в финальных ансамблях:
# седьмой нашей сетью (+K) и вместо hvA_t3_d192_s75 (swap). Ждёт ftk KD1.
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=8 POLARS_MAX_THREADS=8
until grep -q "KD1 ftk:" logs/fa/progress.txt; do sleep 30; done
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
K=$(d fa_kd_hvA_t3_new)
[ -f $K/val_scores_ftk.parquet ] || { echo "нет ftk у KD1"; exit 1; }
nice -n 19 uv run python scripts/compare_val.py $(d hvA_t3_d192_s75) $K 2>&1 | tail -3
O5=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74; do O5="$O5 $(d $m):1:1"; done
T="$(d hvA_t3_d192_s75):1:1"; KK="$K:1:1"
X=""; for s in 991 992 993 994; do X="$X $(d hvz_st192_mix31_s$s):1:0.5"; done
Y=""; for s in 1001 1002 1003; do Y="$Y $(d hvz_st192_mix36_s$s):1:0.5"; done; Y="$Y $(d hvz_st256_mix36_s1004):1:0.5"
F=""; for s in 1012 1013 1014; do F="$F $(d hvz_st_mix40_s$s):1:0.5"; done
G=""; for s in 1022 1023 1024; do G="$G $(d hvz_st_mix44_s$s):1:0.5"; done
H=""; for s in 1032 1033 1034; do H="$H $(d hvz_st_mix48_s$s):1:0.5"; done
pl() { local P=""; for s in 981 982 983 984; do P="$P $(d hvz_pl192_mix23_s$s):$1:0.5"; done; echo $P; }
v() { grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1; }
e() { nice -n 19 uv run python scripts/ensemble.py --a 1 --val-ft "$@" 2>&1 | v; }
echo "наши 6: $(e $O5 $T)"
echo "наши 6 + KD1: $(e $O5 $T $KK)"
echo "наши 6, KD1 вместо hvA_t3: $(e $O5 $KK)"
echo "ens28k = ens27 + KD1: $(e --name ens28k_our6kd1_mix31x4_mix36x4_mix40x3_mix44x3_mix48x3_pl02 $O5 $T $KK $X $Y $F $G $H $(pl 1.5))"
echo "ens24k = ens23 + KD1: $(e --name ens24k_our6kd1_mix36x4_mix40x3_mix44x3_mix48x3_pl02 $O5 $T $KK $Y $F $G $H $(pl 1.25))"
echo "ens20k = ens19 + KD1: $(e --name ens20k_our6kd1_mix40x3_mix44x3_mix48x3_pl02 $O5 $T $KK $F $G $H $(pl 1.0))"
echo "ens27s = ens27, KD1 вместо hvA_t3: $(e --name ens27s_our6swap_mix31x4_mix36x4_mix40x3_mix44x3_mix48x3_pl02 $O5 $KK $X $Y $F $G $H $(pl 1.4375))"
echo "ens23s = ens23, KD1 вместо hvA_t3: $(e --name ens23s_our6swap_mix36x4_mix40x3_mix44x3_mix48x3_pl02 $O5 $KK $Y $F $G $H $(pl 1.1875))"
for n in ens28k_our6kd1_mix31x4_mix36x4_mix40x3_mix44x3_mix48x3_pl02 ens24k_our6kd1_mix36x4_mix40x3_mix44x3_mix48x3_pl02 ens20k_our6kd1_mix40x3_mix44x3_mix48x3_pl02 ens27s_our6swap_mix31x4_mix36x4_mix40x3_mix44x3_mix48x3_pl02 ens23s_our6swap_mix36x4_mix40x3_mix44x3_mix48x3_pl02; do
  nice -n 19 uv run python scripts/validate_submission.py outputs/submissions/$n.parquet 2>&1 | tail -1 | cut -c1-120
done
echo ГОТОВО
