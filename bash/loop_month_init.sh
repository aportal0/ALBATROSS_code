#!/usr/bin/env bash
# Loop plot_spei_metrics.py over INIT_MONTH 1..12

set -uo pipefail

SCRIPT="/home/alice/Desktop/UniBo/code/ALBATROSS_code/python/plot_spei_metrics.py"

for m in $(seq 1 12); do
  echo "=== INIT_MONTH = ${m} ==="
  sed -i -E "s/^([[:space:]]*INIT_MONTH[[:space:]]*=[[:space:]]*)12[[:space:]]*$/\1${m}/" "${SCRIPT}"
  python3 "${SCRIPT}" || echo "failed for INIT_MONTH=${m}"
done

