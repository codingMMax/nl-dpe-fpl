#!/usr/bin/env bash
# cleanup_results_layout.sh — finish the results layout of 2026-11-02 (LEDGER): the four live tables now live in
# dse/results/new/ as *_results_new.csv, and their old paths in dse/results/ are no longer read or written. The agent
# cannot delete files; you run this. Without --go it only checks and lists (a dry run). A table is removed only when
# its copy in new/ is byte-identical, so nothing is lost. Usage: bash v3/tools/cleanup_results_layout.sh [--go]
set -euo pipefail
cd "$(dirname "$0")/../.."
R=v3/dse/results
GO=0
[[ "${1:-}" == "--go" ]] && GO=1
kept=0
for t in attn_vtr attn_priced fc_vtr fc_priced; do
  old="$R/${t}_results.csv"
  new="$R/new/${t}_results_new.csv"
  if [[ ! -e "$old" ]]; then
    echo "absent        $old"
  elif [[ ! -f "$new" ]] || ! cmp -s "$old" "$new"; then
    echo "KEPT          $old  ($new is missing or differs)"
    kept=1
  elif git ls-files --error-unmatch "$old" >/dev/null 2>&1; then
    if (( GO )); then git rm -q "$old" && echo "git rm        $old"; else echo "would git rm  $old  (= $new)"; fi
  else
    if (( GO )); then rm -f "$old" && echo "rm            $old"; else echo "would rm      $old  (= $new)"; fi
  fi
done
if (( kept )); then
  echo "a table was kept: its copy in new/ differs; compare the two before removing anything"
  exit 1
fi
(( GO )) && echo "done; the new folders to add when you commit: git add $R/new $R/old" || echo "dry run; --go removes them"
