#!/bin/bash
# run_all.sh — the DSE pipeline of v3/dse/README.md, from the priced rows to the pages. The two new VTR tables
# (results/new/fc_vtr_results_new.csv, results/new/attn_vtr_results_new.csv) are inputs; the old design's tables in
# results/old/ are frozen and never read or written here. Stops at the first failing step.
set -euo pipefail
cd "$(dirname "$0")/../.."                                 # the repository root
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/v3/work/tmp
mkdir -p "$TMPDIR"
MPL=${MPL_PYTHON:-/mnt/vault0/jiajunh5/miniconda3/bin/python}   # the Python that has matplotlib
export DSE_RESULTS=${DSE_RESULTS:-$PWD/v3/dse/results}          # the results folder (a scratch copy for a rehearsal)
python3 v3/dse/fc_rows.py "$DSE_RESULTS/new/fc_priced_results_new.csv" --vtr "$DSE_RESULTS/new/fc_vtr_results_new.csv"
python3 v3/dse/attn_rows.py "$DSE_RESULTS/new/attn_priced_results_new.csv" --vtr "$DSE_RESULTS/new/attn_vtr_results_new.csv"
python3 v3/dse/check_energy.py                        # the two priced tables against an independent pricing of the ledger
python3 v3/dse/rank.py
python3 v3/dse/breakdown.py
python3 v3/dse/config_table.py > v3/work/tmp/config_table.log        # the config tables + every build's critical path (15 s; the tables in the log and in results/attn_config_table.md)
"$MPL" v3/dse/plot_dse.py
python3 v3/dse/results_page.py
echo "run_all: done -> $DSE_RESULTS/"
