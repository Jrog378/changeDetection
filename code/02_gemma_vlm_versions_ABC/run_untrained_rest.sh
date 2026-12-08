#!/bin/zsh
# PLAN Amendment 24: untrained Versions A and B on folds Boone and LCSO (inference only).
cd /Users/justin/School/Fall2026/changeDetection
PY=.venv-vlm/bin/python
echo "start $(date)"
for F in fold_Boone fold_LCSO; do
  $PY -u src/vlmB_zero.py $F > logs/vlmB_0_$F.score.log 2>&1; echo "  B0 $F exit $? $(date)"
  $PY -u src/vlmA2.py score --fold $F --zero > logs/vlm0_48_$F.score.log 2>&1; echo "  A0 $F exit $? $(date)"
done
echo "UNTRAINED DONE $(date)"
