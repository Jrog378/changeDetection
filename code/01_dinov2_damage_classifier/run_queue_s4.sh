#!/bin/zsh
# Stage 4 combined model + leave-one-out (PLAN Addendum 4), one process each.
cd /Users/justin/School/experiments/ian_dino_layers
PY=/Users/justin/School/.venv/bin/python
for spec in "ft_S4 --channels B --late C --aux C" "ft_S4_noEB --late C --aux C" "ft_S4_noLC --channels B --aux C" "ft_S4_noXC --channels B --late C"; do
  set -- ${=spec}
  echo "start $1 $(date)" >> out/queue_s4.log
  $PY ft.py --name "$@" > out/$1.log 2>&1
  echo "end $1 $(date)" >> out/queue_s4.log
done
echo "QUEUE S4 DONE $(date)" >> out/queue_s4.log
