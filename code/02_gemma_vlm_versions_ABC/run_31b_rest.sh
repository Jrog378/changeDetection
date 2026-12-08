#!/bin/zsh
# PLAN Amendment 20: Version C (31B, own vision encoder) on folds Boone and LCSO. Same recipe as TFD.
cd /Users/justin/school/Fall2026/changeDetection
PY=.venv-vlm/bin/python
until grep -q "LORA DIAG DONE" logs/queue_lora_diag.log; do sleep 30; done
echo "start $(date)"
for f in fold_Boone fold_LCSO; do
  $PY -u src/vlm31.py score --fold $f --zero > logs/vlm31_0_$f.score.log 2>&1; echo "  $f out of the box exit $? $(date)"
  $PY -u src/vlm31.py train --fold $f > logs/vlm31_V_$f.train.log 2>&1; echo "  $f train exit $? $(date)"
  $PY -u src/vlm31.py score --fold $f > logs/vlm31_V_$f.score.log 2>&1; echo "  $f trained score exit $? $(date)"
done
echo "QUEUE 31B REST DONE $(date)"
