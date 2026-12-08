#!/bin/bash
# 09.12 (последний слот): ens18, но вместо hvA_t3_d192_s75 — KD1 Ксении. На Public ens23s (KD1) > ens23 на 0.00013,
# а убирание старых поколений (mix31, mix36) вредит, поэтому база — ens18 (лучший Public 0.39467).
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=8 POLARS_MAX_THREADS=8
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
K=$(d fa_kd_hvA_t3_new)
O5=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74; do O5="$O5 $(d $m):1:1"; done
X=""; for s in 991 992 993 994; do X="$X $(d hvz_st192_mix31_s$s):1:0.5"; done
Y=""; for s in 1001 1002 1003; do Y="$Y $(d hvz_st192_mix36_s$s):1:0.5"; done; Y="$Y $(d hvz_st256_mix36_s1004):1:0.5"
pl() { local P=""; for s in 981 982 983 984; do P="$P $(d hvz_pl192_mix23_s$s):$1:0.5"; done; echo $P; }
v() { grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1; }
e() { uv run python scripts/ensemble.py --a 1 --val-ft "$@" 2>&1 | v; }
N=ens18s_our6swap_mix31x4_mix36x4_pl02
echo "ens18s: $(e --name $N $O5 $K:1:1 $X $Y $(pl 0.875))"
uv run python scripts/validate_submission.py outputs/submissions/$N.parquet 2>&1 | tail -1 | cut -c1-120
uv run python -c "
import polars as pl, numpy as np
a=pl.read_parquet('outputs/submissions/ens18_our6_mix31x4_mix36x4_pl02.parquet'); b=pl.read_parquet('outputs/submissions/$N.parquet')
j=a.join(b,on=['feed_id','item_id']); print('корр. с ens18:', round(np.corrcoef(j['score'],j['score_right'])[0,1],5), len(j))"
echo ГОТОВО
