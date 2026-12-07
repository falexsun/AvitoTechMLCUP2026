#!/bin/bash
# Финальные ансамбли после run_hvz10 (08.12): наши 6 + ученики mix36 / mix40 / mix44 / mix48 + popularity-light (доля 0.2,
# вес каждой A / 16). Ждёт «hvz10: ГОТОВО» и ≥ 15 ГБ доступной RAM (параллельно KD1 ~95 ГБ и дообучение ~8 ГБ; ensemble.py берёт ~5–10 ГБ). Журнал — logs/hv/ens_final.log.
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=8 POLARS_MAX_THREADS=8
until grep -q "hvz10: ГОТОВО" logs/hv/progress.txt; do sleep 60; done
sleep 60
until [ $(free -g | awk "/^Mem:/{print \$7}") -ge 15 ]; do sleep 60; done
echo "старт $(date -u +%H:%M) UTC"
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
O=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74 hvA_t3_d192_s75; do O="$O $(d $m):1:1"; done
X=""; for s in 991 992 993 994; do X="$X $(d hvz_st192_mix31_s$s):1:0.5"; done
Y=""; for s in 1001 1002 1003; do Y="$Y $(d hvz_st192_mix36_s$s):1:0.5"; done; Y="$Y $(d hvz_st256_mix36_s1004):1:0.5"
F=""; for s in 1012 1013 1014; do F="$F $(d hvz_st_mix40_s$s):1:0.5"; done
G=""; for s in 1022 1023 1024; do G="$G $(d hvz_st_mix44_s$s):1:0.5"; done
H=""; for s in 1032 1033 1034; do [ -n "$(d hvz_st_mix48_s$s)" ] && H="$H $(d hvz_st_mix48_s$s):1:0.5"; done
nH=$(echo $H | wc -w)
pl() { local P=""; for s in 981 982 983 984; do P="$P $(d hvz_pl192_mix23_s$s):$1:0.5"; done; echo $P; }
w() { python3 -c "print($1/16)"; }
v() { grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1; }
e() { nice -n 19 uv run python scripts/ensemble.py --a 1 --val-ft "$@" 2>&1 | v; }
A1=$((6+4+3+3+nH)); A2=$((6+3+3+nH)); A3=$((A1+4))
N1=ens$((A1+4))_our6_mix36x4_mix40x3_mix44x3_mix48x${nH}_pl02
N2=ens$((A2+4))_our6_mix40x3_mix44x3_mix48x${nH}_pl02
N3=ens$((A3+4))_our6_mix31x4_mix36x4_mix40x3_mix44x3_mix48x${nH}_pl02
echo "пул mix48 x$nH: $(e $H)"
echo "ens18 (Public 0.39467): $(e $O $X $Y $(pl 0.875))"
echo "$N1: $(e --name $N1 $O $Y $F $G $H $(pl $(w $A1)))"
echo "$N2: $(e --name $N2 $O $F $G $H $(pl $(w $A2)))"
echo "$N3: $(e --name $N3 $O $X $Y $F $G $H $(pl $(w $A3)))"
for n in $N1 $N2 $N3; do nice -n 19 uv run python scripts/validate_submission.py outputs/submissions/$n.parquet 2>&1 | tail -1; done
nice -n 19 uv run python -c "
import polars as pl, numpy as np, sys
a=pl.read_parquet('outputs/submissions/ens18_our6_mix31x4_mix36x4_pl02.parquet')
for n in sys.argv[1:]:
    b=pl.read_parquet(f'outputs/submissions/{n}.parquet'); j=a.join(b,on=['feed_id','item_id']); print(n, 'корр. с ens18:', round(np.corrcoef(j['score'],j['score_right'])[0,1],4))
" $N1 $N2 $N3 2>&1 | tail -3
echo "ГОТОВО $(date -u +%H:%M) UTC"
