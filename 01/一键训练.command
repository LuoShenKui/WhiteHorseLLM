#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
if (( $# )); then
  exec ./首轮对照.command "$@"
fi
export HF_HUB_OFFLINE=1
export WHR_ROUND3="runs/er-$(date +%Y%m%d-%H%M%S)"
{
  python3.11 -u setup/prepare.py
  caffeinate -i .venv/bin/python -u round3.py --er-only
  .venv/bin/python -m whr.stress_export er
  .venv/bin/python -m whr.stress_report --er-only
  echo "$WHR_ROUND3/白马模型-第三轮-ER"
} 2>&1 | tee "$WHR_ROUND3.log"
