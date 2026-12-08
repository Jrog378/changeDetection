#!/bin/zsh
# HOT comparison after every training queue (PLAN Addendum 2).
C=/Users/justin/School/experiments/ian_change
until grep -q "QUEUE V3B DONE" $C/out/queue_v3.log 2>/dev/null; do sleep 30; done
cd $C
echo "start hot $(date)" >> out/queue_v3.log
/Users/justin/School/.venv/bin/python hot.py run > out/hot_run.log 2>&1 && /Users/justin/School/.venv/bin/python hot.py compare > out/hot_compare.log 2>&1
echo "HOT DONE exit $? $(date)" >> out/queue_v3.log
