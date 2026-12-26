#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
export HF_HUB_OFFLINE=1
export WHR_ROUND3="${1:-runs/round3-$(date +%Y%m%d-%H%M%S)}"
{
  caffeinate -i .venv/bin/python -u round3.py
  caffeinate -i .venv/bin/python -u -m whr.stress_audit
  .venv/bin/python -m whr.stress_report
  "${WHR_PLOT_PYTHON:-.venv/bin/python}" -m whr.stress_plot
  echo "$WHR_ROUND3/报告.md"
} 2>&1 | tee -a "$WHR_ROUND3.log"
