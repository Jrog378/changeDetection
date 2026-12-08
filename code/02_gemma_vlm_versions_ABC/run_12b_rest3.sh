#!/bin/zsh
# Reruns after the mask bug (PLAN Amendment 15), fold TFD unless noted. One job at a time.
cd /Users/justin/School/Fall2026/changeDetection
PY=.venv-vlm/bin/python
echo "start $(date)"
$PY -u src/vlmA2.py score --fold fold_TFD --zero > logs/vlm0_48_fold_TFD.score.log 2>&1; echo "  zero exit $? $(date)"
$PY -u src/vlm_score.py --fold A_fold_TFD --adapter out/vlmA/fold_TFD --out out/vlmA_rescored/fold_TFD > logs/vlmA_rescored_fold_TFD.score.log 2>&1; echo "  A rescore exit $? $(date)"
$PY -u src/gemma_assist.py run > logs/gemma_assist.log 2>&1; echo "  severity answers exit $? $(date)"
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
