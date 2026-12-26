#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
export HF_HUB_OFFLINE=1
export WHR_ROUND2="runs/round2-$(date +%Y%m%d-%H%M%S)"
{
  caffeinate -i .venv/bin/python -u round2.py
  .venv/bin/python -m whr.signs
  if [[ -d "$WHR_ROUND2/白马模型-第二轮" ]]; then
    caffeinate -i .venv/bin/python -u -m whr.date_replay
    .venv/bin/python -m whr.export_replay
    .venv/bin/python -m whr.round2_report
    echo "$WHR_ROUND2/报告.md"
  else
    echo "日期任务未通过验证，保留训练和重放记录，未融合。"
  fi
} 2>&1 | tee "$WHR_ROUND2.log"
