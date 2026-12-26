#!/bin/zsh
set -euo pipefail
cd "${0:A:h}/../../.."
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
work=training/05-agent-alignment/全参
p=.venv/bin/python
exec >>"$work/任务.log" 2>&1
date
while [[ ! -e $work/完成.json && ! -e $work/暂停 ]]; do
  if [[ "$(/usr/sbin/sysctl -n kern.memorystatus_vm_pressure_level)" != 1 ]]; then
    sleep 30
    continue
  fi
  rc=0
  "$p" -u "$work/train.py" || rc=$?
  if [[ $rc == 75 ]]; then sleep 60; elif [[ $rc != 0 ]]; then exit $rc; fi
done
if [[ -e $work/暂停 ]]; then exit 0; fi
"$p" -u "$work/export.py"
"$p" -u "$work/evaluate.py"
date
