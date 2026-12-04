#!/bin/bash
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
until grep -qE "hvz8: ГОТОВО|hvz8: .*стоп" logs/hv/progress.txt; do sleep 60; done
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
O=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74 hvA_t3_d192_s75; do O="$O $(d $m):1:1"; done
M=""; for s in 961 962 963 964 965 966 967 968; do M="$M $(d hvz_st192_mix15_s$s):1:0.5"; done
N=""; for s in 971 972 973 974; do N="$N $(d hvz_st192_mix23_s$s):1:0.5"; done
P=""; for s in 981 982 983 984; do P="$P $(d hvz_pl192_mix23_s$s):1.125:0.5"; done
P1=""; for s in 981 982 983 984; do P1="$P1 $(d hvz_pl192_mix23_s$s):1:0.5"; done
v() { grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1; }
echo "pl x4: $(uv run python scripts/ensemble.py --a 1 --val-ft $P1 2>&1 | v)"
echo "ens18 (A): $(uv run python scripts/ensemble.py --a 1 --val-ft --name ens18_our6_mix15x8_mix23x4 $O $M $N 2>&1 | v)"
echo "ens22 (A + pl x4 доля 0.2): $(uv run python scripts/ensemble.py --a 1 --val-ft --name ens22_our6_mix15x8_mix23x4_pl02 $O $M $N $P 2>&1 | v)"
for n in ens18_our6_mix15x8_mix23x4 ens22_our6_mix15x8_mix23x4_pl02; do uv run python scripts/validate_submission.py outputs/submissions/$n.parquet 2>&1 | tail -1; done
uv run python -c "
import polars as pl, numpy as np
a=pl.read_parquet(\"outputs/submissions/ens25_our6_hvz19_ft05.parquet\")
for n in [\"ens18_our6_mix15x8_mix23x4\",\"ens22_our6_mix15x8_mix23x4_pl02\"]:
    b=pl.read_parquet(f\"outputs/submissions/{n}.parquet\"); j=a.join(b,on=[\"feed_id\",\"item_id\"]); print(n, \"корр. с ens25:\", len(j), round(np.corrcoef(j[\"score\"],j[\"score_right\"])[0,1],4))
" 2>&1 | tail -2
echo ГОТОВО
