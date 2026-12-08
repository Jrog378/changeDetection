#!/bin/zsh
# PLAN Amendment 18. Waits for the 31B queue, then one variant at a time (a fresh model each).
cd /Users/justin/school/Fall2026/changeDetection
until grep -q "QUEUE 31B DONE" logs/queue_31b.log; do sleep 30; done
echo "start $(date)"
.venv-vlm/bin/python -u src/vlmB_zero.py > logs/vlmB_0_fold_TFD.score.log 2>&1; echo "  Version B out of the box exit $? $(date)"
for v in P A B B2 C D; do
  .venv-vlm/bin/python -u src/lora_diag.py $v > logs/lora_diag_$v.log 2>&1; echo "  $v exit $? $(date)"
done
echo "LORA DIAG DONE $(date)"
