#!/bin/zsh
# Waits for the DINO training queue to finish, then trains and scores the mean-pooling YOLO models one at a time:
# house first (~1 h), then cloud (~2.7 h). Each is a fresh run in its own process (never resumed).
cd /Users/justin/School/Fall2026
PY=~/miniconda3/bin/python
until grep -q "QUEUE DONE" /Users/justin/School/experiments/ian_dino_layers/out/queue.log 2>/dev/null; do sleep 60; done
echo "start house $(date)"
$PY train_yolo_avg.py house > runs/segment/house_seg_avg.log 2>&1 && $PY eval_yolo_house.py runs/segment/house_seg_avg
echo "start cloud $(date)"
$PY train_yolo_avg.py cloud > runs/segment/hrc_cloud_avg.log 2>&1 && $PY eval_yolo_cloud.py runs/segment/hrc_cloud_avg
echo "AVG QUEUE DONE $(date)"
