#!/bin/zsh
cd /Users/justin/School/Fall2026/changeDetection
PY=.venv-vlm/bin/python
one() {
  F=$1
  $PY -u src/vlmB.py train --fold $F --outdir out/vlmB > logs/vlmB_$F.train.log 2>&1
  $PY -u src/vlmB.py train --fold $F --init out/vlmB --outdir out/vlmB_s1b --epochs 6 --lr 5e-4 > logs/vlmB_s1b_$F.train.log 2>&1
  if [ $F != all_dev ]; then $PY -u src/vlmB.py score --fold $F --outdir out/vlmB_s1b > logs/vlmB_s1b_$F.score.log 2>&1; fi
  echo "done $F $(date)"
}
echo "start $(date)"
one fold_Boone & one fold_LCSO & wait
one all_dev
echo "QUEUE B2 DONE $(date)"
