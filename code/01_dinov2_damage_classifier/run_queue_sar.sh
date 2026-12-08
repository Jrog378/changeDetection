#!/bin/zsh
# PLAN Addendum 9: SAR pixel layers at E, one process per arm
cd /Users/justin/School/experiments/ian_dino_layers
PY=/Users/justin/School/.venv/bin/python
for spec in "ft_ES:S" "ft_ESD:S,D"; do
  name=${spec%%:*}; ch=${spec#*:}
  [[ -f out/$name/report.json ]] && continue
  $PY ft.py --name $name --channels $ch > out/$name.log 2>&1
done
echo SAR QUEUE DONE $(date) >> out/queue.log
