#!/bin/zsh
# Remaining 12B results (PLAN Amendments 8-9): untrained 12B on tight crops, Version A retry, clean LoRA test. TFD fold.
cd /Users/justin/School/Fall2026/changeDetection
PY=.venv-vlm/bin/python
while pgrep -f "vlmA2.py train --fold fold_TFD --limit" >/dev/null; do sleep 10; done
until grep -q "done fold_LCSO" logs/queue_B2.log; do sleep 20; done          # keep the GPU to two or three jobs
echo "start zero $(date)"
$PY -u src/vlmA2.py score --fold fold_TFD --zero > logs/vlm0_48_fold_TFD.score.log 2>&1; echo "  zero exit $? $(date)"
$PY -u src/vlmA2.py train --fold fold_TFD > logs/vlmA2_fold_TFD.train.log 2>&1; echo "  A2 train exit $? $(date)"
$PY -u src/vlmA2.py score --fold fold_TFD > logs/vlmA2_fold_TFD.score.log 2>&1; echo "  A2 score exit $? $(date)"
# clean LoRA test: both arms start from the 9-epoch projector, 3 more epochs at lr 5e-5, with / without LoRA
for arm in c_proj c_lora; do
  FL=""; [ $arm = c_lora ] && FL="--lora"
  $PY -u src/vlmB.py train --fold fold_TFD --init out/vlmB_s1b --outdir out/vlmB_$arm --epochs 3 --lr 5e-5 ${=FL} > logs/vlmB_${arm}_fold_TFD.train.log 2>&1
  $PY -u src/vlmB.py score --fold fold_TFD --outdir out/vlmB_$arm > logs/vlmB_${arm}_fold_TFD.score.log 2>&1; echo "  $arm exit $? $(date)"
done
echo "QUEUE 12B REST DONE $(date)"
