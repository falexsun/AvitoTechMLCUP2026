#!/bin/bash
# 08.12: ансамбли с учениками run_hvz11 / run_hvz11b. Этап 1 — после двух popularity-light на mix48: доля pl 0.2
# (вес каждой = A · 0.25 / число pl), pl заменены новыми (pl48) или добавлены к старым (pl23 + pl48). Этап 2 — после
# hvz_st_mix48_s1035: то же с mix48 ×4. Базы — ens23 (mix36…mix48) и ens27 (+ mix31). Журнал — logs/hv/ens_late.log.
cd ~/projects/AvitoTechMLCUP2026; export PATH=$HOME/.local/bin:$PATH
export OMP_NUM_THREADS=8 POLARS_MAX_THREADS=8
P=logs/hv/progress.txt
d() { ls -d outputs/models/*_fa_$1 2>/dev/null | tail -1; }
O=""; for m in nn_hybrid_e12_kd05_cf nn_hybrid_e12_hv nn_hybrid_e12_hv_kd05_cf_aux_t2 hvA_t2_s73 hvA_t2_s74 hvA_t3_d192_s75; do O="$O $(d $m):1:1"; done
X=""; for s in 991 992 993 994; do X="$X $(d hvz_st192_mix31_s$s):1:0.5"; done
Y=""; for s in 1001 1002 1003; do Y="$Y $(d hvz_st192_mix36_s$s):1:0.5"; done; Y="$Y $(d hvz_st256_mix36_s1004):1:0.5"
F=""; for s in 1012 1013 1014; do F="$F $(d hvz_st_mix40_s$s):1:0.5"; done
G=""; for s in 1022 1023 1024; do G="$G $(d hvz_st_mix44_s$s):1:0.5"; done
v() { grep -oE "ансамбль [0-9]+: val [^;]*" | tail -1; }
e() { nice -n 19 uv run python scripts/ensemble.py --a 1 --val-ft "$@" 2>&1 | v; }
pls() { local w=$1 P=""; shift; for m in "$@"; do P="$P $(d $m):$w:0.5"; done; echo $P; }
run() {  # $1 метка этапа; mix48 — в $H (nH сетей)
  local nH=$(echo $H | wc -w) PL23="hvz_pl192_mix23_s981 hvz_pl192_mix23_s982 hvz_pl192_mix23_s983 hvz_pl192_mix23_s984"
  local PL48="" s; for s in 1041 1042; do [ -n "$(d hvz_pl192_mix48_s$s)" ] && PL48="$PL48 hvz_pl192_mix48_s$s"; done
  local n48=$(echo $PL48 | wc -w); [ $n48 -eq 0 ] && { echo "$1: нет новых popularity-light"; return; }
  echo "== $1 ($(date -u +%H:%M) UTC): mix48 ×$nH, pl48 ×$n48"
  local base name A out
  for base in 23 27; do
    if [ $base = 23 ]; then A=$((6+4+3+3+nH)); M="$O $Y $F $G $H"; tag=mix36x4_mix40x3_mix44x3_mix48x$nH
    else A=$((6+4+4+3+3+nH)); M="$O $X $Y $F $G $H"; tag=mix31x4_mix36x4_mix40x3_mix44x3_mix48x$nH; fi
    echo "ens$base-база, pl23 ×4: $(e $M $(pls $(python3 -c "print($A*0.25/4)") $PL23))"
    name=ens$((A+n48))_our6_${tag}_pl48x$n48
    echo "$name: $(e --name $name $M $(pls $(python3 -c "print($A*0.25/$n48)") $PL48))"
    name=ens$((A+4+n48))_our6_${tag}_pl23x4_pl48x$n48
    echo "$name: $(e --name $name $M $(pls $(python3 -c "print($A*0.25/(4+$n48))") $PL23 $PL48))"
  done
  ls -t outputs/submissions/ | head -4 | while read f; do nice -n 19 uv run python scripts/validate_submission.py outputs/submissions/$f 2>&1 | tail -1 | cut -c1-110; done
}
until grep -q "hvz11: ГОТОВО" $P; do sleep 60; done
H=""; for s in 1032 1033 1034; do H="$H $(d hvz_st_mix48_s$s):1:0.5"; done
[ -n "$(d hvz_st_mix48_s1035)" ] && H="$H $(d hvz_st_mix48_s1035):1:0.5"
run "этап 1"
until grep -q "hvz11b: ГОТОВО\|hvz11b: s1035 уже" $P; do sleep 60; done
if [ -n "$(d hvz_st_mix48_s1035)" ] && ! echo "$H" | grep -q s1035; then H="$H $(d hvz_st_mix48_s1035):1:0.5"; run "этап 2"; fi
echo "ГОТОВО $(date -u +%H:%M) UTC"
