#!/bin/zsh
# Stage 1 FT baseline + Stage 3 E arms, one at a time (own process each, so GPU memory is freed between runs)
cd /Users/justin/School/experiments/ian_dino_layers
PY=/Users/justin/School/.venv/bin/python
for spec in "ft:" "ft_EB:B" "ft_EC:C" "ft_EF:F"; do
  name=${spec%%:*}; ch=${spec#*:}
  [[ -f out/$name/report.json ]] && continue
  $PY ft.py --name $name ${ch:+--channels} ${ch:+$ch} > out/$name.log 2>&1
done
echo QUEUE DONE >> out/queue.log
