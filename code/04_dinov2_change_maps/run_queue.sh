#!/bin/zsh
# PLAN.md order after the ian_dino_layers Stage 4 queue: frozen change maps, binary FT, ft_save, fine-tuned maps, scores.
cd /Users/justin/School/experiments/ian_change
PY=/Users/justin/School/.venv/bin/python
L=/Users/justin/School/experiments/ian_dino_layers
until grep -q "QUEUE S4 DONE" $L/out/queue_s4.log 2>/dev/null; do sleep 30; done
step() { echo "start $1 $(date)" >> out/queue.log; shift; "$@"; echo "  exit $? $(date)" >> out/queue.log; }
step maps_frozen $PY changemap.py maps v2 v3 v3rgb > out/maps_frozen.log 2>&1
step bin_ft $PY binary.py ft > out/bin_ft.log 2>&1
(cd $L && step ft_save $PY ft.py --name ft_save --save > $L/out/ft_save.log 2>&1)
step maps_ft $PY changemap.py maps v2ft > out/maps_ft.log 2>&1
step score $PY changemap.py score > out/score.log 2>&1
echo "QUEUE CHANGE DONE $(date)" >> out/queue.log
