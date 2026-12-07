#!/bin/bash
# Ученики mix36 (s1001–1003 d 192, s1004 d 256): пулы и ансамбли на val, сабмиты. Доля popularity-light 0.2: вес каждой = A / 16,
# где A — число остальных сетей.
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=8 POLARS_MAX_THREADS=8
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
O=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74 hvA_t3_d192_s75; do O="$O $(d $m):1:1"; done
N5=""; for s in 971 972 973 974 975; do N5="$N5 $(d hvz_st192_mix23_s$s):1:0.5"; done
X=""; for s in 991 992 993 994; do X="$X $(d hvz_st192_mix31_s$s):1:0.5"; done
Y3=""; for s in 1001 1002 1003; do Y3="$Y3 $(d hvz_st192_mix36_s$s):1:0.5"; done
Y4="$Y3 $(d hvz_st256_mix36_s1004):1:0.5"
pl() { local P=""; for s in 981 982 983 984; do P="$P $(d hvz_pl192_mix23_s$s):$1:0.5"; done; echo $P; }
v() { grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1; }
e() { nice -n 19 uv run python scripts/ensemble.py --a 1 --val-ft "$@" 2>&1 | v; }
echo "пул mix36 x3 (d 192): $(e $Y3)"
echo "пул mix36 x4 (+ d 256): $(e $Y4)"
echo "пул mix31 x4: $(e $X)"
echo "ens19 (для сравнения): $(e $O $N5 $X $(pl 0.9375))"
echo "ens23 = ens19 + mix36 x4: $(e --name ens23_our6_mix23x5_mix31x4_mix36x4_pl02 $O $N5 $X $Y4 $(pl 1.1875))"
echo "ens22 = ens19 + mix36 x3 (без d 256): $(e --name ens22_our6_mix23x5_mix31x4_mix36x3_pl02 $O $N5 $X $Y3 $(pl 1.125))"
echo "ens18 = ens23 без mix23: $(e --name ens18_our6_mix31x4_mix36x4_pl02 $O $X $Y4 $(pl 0.875))"
for n in ens23_our6_mix23x5_mix31x4_mix36x4_pl02 ens22_our6_mix23x5_mix31x4_mix36x3_pl02 ens18_our6_mix31x4_mix36x4_pl02; do
  nice -n 19 uv run python scripts/validate_submission.py outputs/submissions/$n.parquet 2>&1 | tail -1
done
nice -n 19 uv run python -c "
import polars as pl, numpy as np
a=pl.read_parquet(\"outputs/submissions/ens19_our6_mix23x5_mix31x4_pl02.parquet\")
for n in [\"ens23_our6_mix23x5_mix31x4_mix36x4_pl02\",\"ens22_our6_mix23x5_mix31x4_mix36x3_pl02\",\"ens18_our6_mix31x4_mix36x4_pl02\"]:
    b=pl.read_parquet(f\"outputs/submissions/{n}.parquet\"); j=a.join(b,on=[\"feed_id\",\"item_id\"]); print(n, \"корр. с ens19:\", len(j), round(np.corrcoef(j[\"score\"],j[\"score_right\"])[0,1],4))
" 2>&1 | tail -3
echo ГОТОВО
