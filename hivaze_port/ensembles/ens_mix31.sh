#!/bin/bash
# Ученики mix31 (s991–994) и пятый ученик mix23 (s975): пулы и ансамбли на val, сабмиты. Доля popularity-light 0.2: вес каждой = A / 16.
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
O=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74 hvA_t3_d192_s75; do O="$O $(d $m):1:1"; done
M=""; for s in 961 962 963 964 965 966 967 968; do M="$M $(d hvz_st192_mix15_s$s):1:0.5"; done
N=""; for s in 971 972 973 974; do N="$N $(d hvz_st192_mix23_s$s):1:0.5"; done
N5="$N $(d hvz_st192_mix23_s975):1:0.5"
X=""; for s in 991 992 993 994; do X="$X $(d hvz_st192_mix31_s$s):1:0.5"; done
pl() { local P=""; for s in 981 982 983 984; do P="$P $(d hvz_pl192_mix23_s$s):$1:0.5"; done; echo $P; }
v() { grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1; }
e() { uv run python scripts/ensemble.py --a 1 --val-ft "$@" 2>&1 | v; }
echo "пул mix31 x4: $(e $X)"
echo "пул mix23 x4: $(e $N)"
echo "пул mix23 x5: $(e $N5)"
echo "ens26 = ens22 + mix31 x4: $(e --name ens26_our6_mix15x8_mix23x4_mix31x4_pl02 $O $M $N $X $(pl 1.375))"
echo "ens27 = ens26 + mix23 s975: $(e --name ens27_our6_mix15x8_mix23x5_mix31x4_pl02 $O $M $N5 $X $(pl 1.4375))"
echo "ens19 = наши 6 + mix23 x5 + mix31 x4 + pl (без mix15): $(e --name ens19_our6_mix23x5_mix31x4_pl02 $O $N5 $X $(pl 0.9375))"
for n in ens26_our6_mix15x8_mix23x4_mix31x4_pl02 ens27_our6_mix15x8_mix23x5_mix31x4_pl02 ens19_our6_mix23x5_mix31x4_pl02; do uv run python scripts/validate_submission.py outputs/submissions/$n.parquet 2>&1 | tail -1; done
uv run python -c "
import polars as pl, numpy as np
a=pl.read_parquet(\"outputs/submissions/ens22_our6_mix15x8_mix23x4_pl02.parquet\")
for n in [\"ens26_our6_mix15x8_mix23x4_mix31x4_pl02\",\"ens27_our6_mix15x8_mix23x5_mix31x4_pl02\",\"ens19_our6_mix23x5_mix31x4_pl02\"]:
    b=pl.read_parquet(f\"outputs/submissions/{n}.parquet\"); j=a.join(b,on=[\"feed_id\",\"item_id\"]); print(n, \"корр. с ens22:\", len(j), round(np.corrcoef(j[\"score\"],j[\"score_right\"])[0,1],4))
" 2>&1 | tail -3
echo ГОТОВО
