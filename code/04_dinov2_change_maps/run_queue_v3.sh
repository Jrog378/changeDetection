#!/bin/zsh
# DINOv3 replication (ian_dino_layers PLAN Addendum 5, ian_change PLAN Addendum 1), after the change queue.
L=/Users/justin/School/experiments/ian_dino_layers
C=/Users/justin/School/experiments/ian_change
PY=/Users/justin/School/.venv/bin/python
export BACKBONE=v3
until grep -q "QUEUE CHANGE DONE" $C/out/queue.log 2>/dev/null; do sleep 30; done
LOG=$C/out/queue_v3.log
step() { echo "start $1 $(date)" >> $LOG; local n=$1; shift; "$@" > $C/out/$n.log 2>&1; echo "  exit $? $(date)" >> $LOG; }
cd $L
step tokens_v3 $PY tokens.py
step lp_v3 $PY lp.py
step lp_LB_v3 $PY lp.py --extra B
step ft_v3 $PY ft.py --name ft_v3 --save
step ft_v3_LCXC $PY ft.py --name ft_v3_LCXC --late C --aux C
cd $C
step bin_lp_v3 $PY binary.py lp
step bin_ft_v3 $PY binary.py ft
step maps_v3ft env BACKBONE=v2 $PY changemap.py maps v3ft
step score_all env BACKBONE=v2 $PY changemap.py score
echo "QUEUE V3 DONE $(date)" >> $LOG
