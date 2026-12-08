#!/bin/zsh
# PLAN Addendum 11; starts after the DIRT predictions (Addendum 10) free the GPU
cd /Users/justin/School/experiments/ian_dino_layers
while pgrep -f "test_dirt.py predict" > /dev/null; do sleep 30; done
PY=/Users/justin/School/.venv/bin/python
for spec in "ft_blk::0" "ft_ES_blk:S:0" "ft_cloudaug::0.3" "ft_ES_cloudaug:S:0.3"; do
  name=${spec%%:*}; rest=${spec#*:}; ch=${rest%%:*}; p=${rest#*:}
  [[ -f out/$name/report.json ]] && continue
  $PY ft.py --name $name ${ch:+--channels} ${ch:+$ch} --cloud-aug $p --blank-test > out/$name.log 2>&1
done
echo CLOUDAUG QUEUE DONE $(date) >> out/queue.log
