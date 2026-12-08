#!/bin/zsh
# Remaining 12B results on fold TFD (PLAN Amendments 8, 10, 13). Order: untrained, A3 projection-only, A2 retry, clean LoRA test.
cd /Users/justin/School/Fall2026/changeDetection
PY=.venv-vlm/bin/python
until grep -q "done fold_LCSO" logs/queue_B2.log; do sleep 20; done
echo "start zero $(date)"
$PY -u src/vlmA2.py score --fold fold_TFD --zero > logs/vlm0_48_fold_TFD.score.log 2>&1; echo "  zero exit $? $(date)"
$PY -u src/vlmA2.py train --fold fold_TFD --proj-only --lr 1e-4 --epochs 6 > logs/vlmA3_fold_TFD.train.log 2>&1; echo "  A3 train exit $? $(date)"
$PY -u src/vlmA2.py score --fold fold_TFD --proj-only > logs/vlmA3_fold_TFD.score.log 2>&1; echo "  A3 score exit $? $(date)"
$PY -u src/vlmA2.py train --fold fold_TFD > logs/vlmA2_fold_TFD.train.log 2>&1; echo "  A2 train exit $? $(date)"
$PY -u src/vlmA2.py score --fold fold_TFD > logs/vlmA2_fold_TFD.score.log 2>&1; echo "  A2 score exit $? $(date)"
for arm in c_proj c_lora; do
  FL=""; [ $arm = c_lora ] && FL="--lora"
  $PY -u src/vlmB.py train --fold fold_TFD --init out/vlmB_s1b --outdir out/vlmB_$arm --epochs 3 --lr 5e-5 ${=FL} > logs/vlmB_${arm}_fold_TFD.train.log 2>&1
  $PY -u src/vlmB.py score --fold fold_TFD --outdir out/vlmB_$arm > logs/vlmB_${arm}_fold_TFD.score.log 2>&1; echo "  $arm exit $? $(date)"
done
echo "QUEUE 12B REST DONE $(date)"
