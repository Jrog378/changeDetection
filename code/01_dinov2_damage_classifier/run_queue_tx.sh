#!/bin/zsh
# Stage 3 T / L (fine-tuned) / X arms, one process each, in order (PLAN Addendum 3).
cd /Users/justin/School/experiments/ian_dino_layers
PY=/Users/justin/School/.venv/bin/python
for spec in "ft_TB --token B" "ft_TC --token C" "ft_LB --late B" "ft_LC --late C" "ft_XC --aux C"; do
  set -- ${=spec}
  echo "start $1 $(date)" >> out/queue_tx.log
  $PY ft.py --name "$@" > out/$1.log 2>&1
  echo "end $1 $(date) exit $?" >> out/queue_tx.log
done
echo "QUEUE TX DONE $(date)" >> out/queue_tx.log
