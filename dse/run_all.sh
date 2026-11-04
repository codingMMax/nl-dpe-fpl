#!/bin/bash
# run_all.sh — the DSE pipeline of dse/README.md, from the priced rows to the pages, on the legacy simulator (the one
# the published results came from). The two new VTR tables (results/new/fc_vtr_results_new.csv,
# results/new/attn_vtr_results_new.csv) are inputs; the old design's tables in results/old/ are frozen and never read
# or written here. Stops at the first failing step. It rewrites the tracked files under dse/results/: a rehearsal goes
# to a scratch copy, DSE_RESULTS=/abs/path/to/copy bash dse/run_all.sh.
set -euo pipefail
cd "$(dirname "$0")/.."                                    # the repository root
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/work/tmp
mkdir -p "$TMPDIR"
# the Python that has matplotlib: MPL_PYTHON, else python3 if it has it, else the miniconda of the DSE machine
MPL=${MPL_PYTHON:-}
if [ -z "$MPL" ]; then
  if python3 -c "import matplotlib" 2>/dev/null; then MPL=python3
  elif [ -x /mnt/vault0/jiajunh5/miniconda3/bin/python ]; then MPL=/mnt/vault0/jiajunh5/miniconda3/bin/python
  else echo "run_all: no Python with matplotlib found; set MPL_PYTHON" >&2; exit 1; fi
fi
export DSE_RESULTS=${DSE_RESULTS:-$PWD/dse/results}      # the results folder (a scratch copy for a rehearsal)
python3 dse/fc_rows.py "$DSE_RESULTS/new/fc_priced_results_new.csv" --vtr "$DSE_RESULTS/new/fc_vtr_results_new.csv"
python3 dse/attn_rows.py "$DSE_RESULTS/new/attn_priced_results_new.csv" --vtr "$DSE_RESULTS/new/attn_vtr_results_new.csv"
python3 dse/check_energy.py                           # the two priced tables against an independent pricing of the ledger
python3 dse/rank.py
python3 dse/breakdown.py
python3 dse/config_table.py > "$TMPDIR/config_table.log"  # the config tables + every build's critical path (15 s)
"$MPL" dse/plot_dse.py
python3 dse/results_page.py
echo "run_all: done -> $DSE_RESULTS/"
