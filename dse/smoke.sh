#!/bin/bash
# smoke.sh — the whole chain in about a minute, no VTR run: the simulator's tests, the RTL gates, the legacy
# simulator's tests, then the 90 DSE builds priced by sim/ from the VTR tables, ranked, tabled against the frozen
# results and drawn as Pareto fronts. Every step logs to work/smoke/logs/<step>.log; the summary names each step's
# result; exit 1 if any step failed. The VTR run itself (dse/vtr/vtr_dse.py, hours) is never started here.
#   bash dse/smoke.sh            everything
#   MPL_PYTHON=... bash dse/smoke.sh    the Python that has matplotlib (python3 by default; the figures are skipped
#                                       with a note if none has it)
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/work/tmp
LOGS=$PWD/work/smoke/logs; OUT=$PWD/work/smoke/results
mkdir -p "$LOGS" "$TMPDIR"
fails=0
step() {   # step NAME CMD...: run, log, one summary line
  local name=$1; shift
  if "$@" > "$LOGS/$name.log" 2>&1; then
    printf '  %-18s PASS  %s\n' "$name" "$(tail -1 "$LOGS/$name.log" | cut -c1-100)"
  else
    printf '  %-18s FAIL  %s  [work/smoke/logs/%s.log]\n' "$name" "$(grep -m1 -E 'Error|FAIL|assert' "$LOGS/$name.log" | cut -c1-90)" "$name"
    fails=$((fails + 1))
  fi
}
echo "[sim]       the simulator in sim/"
step testSchedule     python3 sim/tests/testSchedule.py
step testCore         python3 sim/tests/testCore.py
echo "[rtl]       the twins, the lint, the head's parameters against the legacy model"
step check_twins      python3 rtl/tools/check_twins.py
step lint_rtl         python3 rtl/tools/lint_rtl.py
step check_head_params python3 rtl/tools/check_head_params.py
echo "[legacy]    the legacy simulator's ten tests (the published results' simulator)"
step legacy_tests     python3 sim/legacy/f2_check.py --tag smoke
echo "[dse]       the 90 builds: VTR tables + sim/ -> priced tables -> rankings -> fronts"
step price            python3 dse/stage1/price.py --out "$OUT"
step rank             env DSE_RESULTS="$OUT" python3 dse/stage1/rank.py
MPL=${MPL_PYTHON:-python3}
if "$MPL" -c "import matplotlib" 2>/dev/null; then
  step plot_dse       env DSE_RESULTS="$OUT" "$MPL" dse/stage1/plot_dse.py
  echo "              fronts: work/smoke/results/adp/dse_la_fc.png, dse_la_attention.png, dse_adp_cross.png"
else
  printf '  %-18s SKIP  no matplotlib in %s (set MPL_PYTHON)\n' plot_dse "$MPL"
fi
echo
sed -n '2,3p' "$LOGS/price.log"
echo
python3 dse/stage1/show.py dse/results/stage1 --against "$OUT" | sed "s#$PWD/##g"
echo
if [ "$fails" -eq 0 ]; then echo "smoke: ALL PASS (logs work/smoke/logs/)"; else echo "smoke: $fails step(s) FAILED (logs work/smoke/logs/)"; exit 1; fi
