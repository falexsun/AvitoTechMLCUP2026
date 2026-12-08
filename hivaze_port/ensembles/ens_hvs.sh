#!/bin/bash
# 08.12: наши 6 сетей с новым дообучением по фолдам (--hv-sched, ветка fa_control из run_fa_queue / run_fa_ft5) вместо
# прежнего: для каждой — папка <ts>_fa_<сеть>_hvs со ссылками (train как был; val_scores_ftk и test_scores_ft — fa_control).
# Те же составы, что ens_final.sh, с прежними и новыми ветками.
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=8 POLARS_MAX_THREADS=8
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
OUR="nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74 hvA_t3_d192_s75"
TS=$(date -u +%Y%m%d-%H%M)
for m in $OUR; do
  s=$(d $m); [ -n "$(d ${m}_hvs)" ] && continue
  [ -f $s/val_scores_fa_control.parquet ] || { echo "нет fa_control у $m"; exit 1; }
  t=outputs/models/${TS}_fa_${m}_hvs; mkdir -p $t
  ln -s $PWD/$s/val_scores.parquet $t/val_scores.parquet; ln -s $PWD/$s/test_scores.parquet $t/test_scores.parquet
  ln -s $PWD/$s/val_scores_fa_control.parquet $t/val_scores_ftk.parquet
  ln -s $PWD/$s/test_scores_fa_control.parquet $t/test_scores_ft.parquet
done
O=""; for m in $OUR; do O="$O $(d $m):1:1"; done
Oh=""; for m in $OUR; do Oh="$Oh $(d ${m}_hvs):1:1"; done
X=""; for s in 991 992 993 994; do X="$X $(d hvz_st192_mix31_s$s):1:0.5"; done
Y=""; for s in 1001 1002 1003; do Y="$Y $(d hvz_st192_mix36_s$s):1:0.5"; done; Y="$Y $(d hvz_st256_mix36_s1004):1:0.5"
F=""; for s in 1012 1013 1014; do F="$F $(d hvz_st_mix40_s$s):1:0.5"; done
G=""; for s in 1022 1023 1024; do G="$G $(d hvz_st_mix44_s$s):1:0.5"; done
H=""; for s in 1032 1033 1034; do H="$H $(d hvz_st_mix48_s$s):1:0.5"; done
pl() { local P=""; for s in 981 982 983 984; do P="$P $(d hvz_pl192_mix23_s$s):$1:0.5"; done; echo $P; }
v() { grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1; }
e() { nice -n 19 uv run python scripts/ensemble.py --a 1 --val-ft "$@" 2>&1 | v; }
echo "наши 6, прежнее дообучение: $(e $O)"
echo "наши 6, новое дообучение: $(e $Oh)"
echo "ens27h: $(e --name ens27h_our6hvs_mix31x4_mix36x4_mix40x3_mix44x3_mix48x3_pl02 $Oh $X $Y $F $G $H $(pl 1.4375))"
echo "ens23h: $(e --name ens23h_our6hvs_mix36x4_mix40x3_mix44x3_mix48x3_pl02 $Oh $Y $F $G $H $(pl 1.1875))"
echo "ens19h: $(e --name ens19h_our6hvs_mix40x3_mix44x3_mix48x3_pl02 $Oh $F $G $H $(pl 0.9375))"
for n in ens27h_our6hvs_mix31x4_mix36x4_mix40x3_mix44x3_mix48x3_pl02 ens23h_our6hvs_mix36x4_mix40x3_mix44x3_mix48x3_pl02 ens19h_our6hvs_mix40x3_mix44x3_mix48x3_pl02; do
  nice -n 19 uv run python scripts/validate_submission.py outputs/submissions/$n.parquet 2>&1 | tail -1
done
nice -n 19 uv run python -c "
import polars as pl, numpy as np
for a,b in [('ens27_our6_mix31x4_mix36x4_mix40x3_mix44x3_mix48x3_pl02','ens27h_our6hvs_mix31x4_mix36x4_mix40x3_mix44x3_mix48x3_pl02'),('ens18_our6_mix31x4_mix36x4_pl02','ens27h_our6hvs_mix31x4_mix36x4_mix40x3_mix44x3_mix48x3_pl02')]:
    j=pl.read_parquet(f'outputs/submissions/{a}.parquet').join(pl.read_parquet(f'outputs/submissions/{b}.parquet'),on=['feed_id','item_id']); print(a,'~',b,round(np.corrcoef(j['score'],j['score_right'])[0,1],4))
" 2>&1 | tail -2
echo ГОТОВО
