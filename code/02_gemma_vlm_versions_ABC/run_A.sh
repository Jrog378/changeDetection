#!/bin/zsh
# Arm VA queue: LOAO folds (train -> score held-out area), then all_dev (demo / DIRT), then V0 zero-shot.
cd /Users/justin/School/Fall2026/changeDetection
PY=.venv-vlm/bin/python
M=mlx-community/gemma-4-12B-it-qat-4bit
for F in fold_TFD fold_Boone fold_LCSO all_dev; do
  echo "start $F $(date)"
  $PY -m mlx_vlm.train --model $M --data data/A_$F --train-type lora --train-vision --lora-rank 16 --lora-alpha 32 \
    --lora-dropout 0.05 --learning-rate 1e-4 --batch-size 1 --gradient-accumulation-steps 4 --epochs 2 \
    --steps-per-report 100 --steps-per-eval 400 --val-batches 25 --seed 662 --train-on-completions --grad-checkpoint \
    --max-seq-length 2048 --output-path out/vlmA/$F > logs/vlmA_$F.train.log 2>&1
  echo "  train exit $? $(date)"
  if [ $F != all_dev ]; then
    $PY -u src/vlm_score.py --fold A_$F --adapter out/vlmA/$F --out out/vlmA/$F > logs/vlmA_$F.score.log 2>&1
    echo "  score exit $? $(date)"
  fi
done
for F in fold_TFD fold_Boone fold_LCSO; do
  $PY -u src/vlm_score.py --fold A_$F --out out/vlm0/$F > logs/vlm0_$F.score.log 2>&1
  echo "  vlm0 $F exit $? $(date)"
done
echo "QUEUE A DONE $(date)"
