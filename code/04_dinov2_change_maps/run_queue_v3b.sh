#!/bin/zsh
L=/Users/justin/School/experiments/ian_dino_layers
C=/Users/justin/School/experiments/ian_change
until grep -q "QUEUE V3 DONE" $C/out/queue_v3.log 2>/dev/null; do sleep 30; done
cd $L
echo "start ft_v3_EBLC $(date)" >> $C/out/queue_v3.log
BACKBONE=v3 /Users/justin/School/.venv/bin/python ft.py --name ft_v3_EBLC --channels B --late C > $C/out/ft_v3_EBLC.log 2>&1
echo "  exit $? $(date)" >> $C/out/queue_v3.log
echo "QUEUE V3B DONE $(date)" >> $C/out/queue_v3.log
