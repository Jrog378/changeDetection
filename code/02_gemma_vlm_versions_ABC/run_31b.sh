#!/bin/zsh
# PLAN Amendment 17: Gemma 4 31B, own vision encoder, without and with training. Fold TFD. One job at a time.
cd /Users/justin/school/Fall2026/changeDetection
PY=.venv-vlm/bin/python
echo "start $(date)"
$PY -u src/vlm31.py score --fold fold_TFD --zero > logs/vlm31_0_fold_TFD.score.log 2>&1; echo "  31B-0 score exit $? $(date)"
$PY -u src/vlm31.py train --fold fold_TFD > logs/vlm31_V_fold_TFD.train.log 2>&1; echo "  31B-V train exit $? $(date)"
$PY -u src/vlm31.py score --fold fold_TFD > logs/vlm31_V_fold_TFD.score.log 2>&1; echo "  31B-V score exit $? $(date)"
echo "QUEUE 31B DONE $(date)"
