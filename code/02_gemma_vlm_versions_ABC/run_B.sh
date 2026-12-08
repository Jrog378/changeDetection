#!/bin/zsh
cd /Users/justin/School/Fall2026/changeDetection
PY=.venv-vlm/bin/python
for F in fold_TFD fold_Boone fold_LCSO all_dev; do
  echo "start $F $(date)"
  $PY -u src/vlmB.py train --fold $F > logs/vlmB_$F.train.log 2>&1; echo "  train exit $? $(date)"
  if [ $F != all_dev ]; then
    $PY -u src/vlmB.py score --fold $F > logs/vlmB_$F.score.log 2>&1; echo "  score exit $? $(date)"
  fi
done
echo "QUEUE B DONE $(date)"
