#!/bin/zsh
# PLAN Addendum 7, after the agent's GPU use.
while pgrep -f "agent.py propose" > /dev/null; do sleep 20; done
cd /Users/justin/School/experiments/hrc_dinov2
PY=/Users/justin/School/.venv/bin/python
$PY hrc_dino.py train --arm lp --name lpdec_lp --epochs 50 --amp bf16 > out/lpdec_lp.log 2>&1 && \
$PY hrc_dino.py train --arm ft --head lindec --init-head out/lpdec_lp/best.pt --name lpdec_ft --epochs 50 --amp bf16 \
    --lr-backbone 1e-5 --lr-head 1e-4 --layer-decay 0.9 --warmup 200 --ema 0.999 > out/lpdec_ft.log 2>&1
$PY hrc_dino.py posthoc --name lpdec_ft >> out/lpdec_ft.log 2>&1; echo "LPDEC DONE exit $? $(date)" >> out/lpdec_ft.log
