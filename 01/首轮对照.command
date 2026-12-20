#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
mkdir -p runs
log_path="runs/$(date +%Y%m%d-%H%M%S).log"
{
  python3.11 -u setup/prepare.py
  caffeinate -i .venv/bin/python -u run_whr_mve.py "$@"
} 2>&1 | tee "$log_path"
