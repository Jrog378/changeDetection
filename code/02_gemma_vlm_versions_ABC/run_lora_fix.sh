#!/bin/zsh
# PLAN Amendment 18: variant C rerun, then the one full low-LoRA-lr run; then the 31B folds of Amendment 20.
cd /Users/justin/school/Fall2026/changeDetection
PY=.venv-vlm/bin/python
echo "start $(date)"
$PY -u src/lora_diag.py C > logs/lora_diag_C.log 2>&1; echo "  C exit $? $(date)"
$PY -u src/vlmB.py train --fold fold_TFD --init out/vlmB_s1b --outdir out/vlmB_lora_lowlr --epochs 3 --lr 5e-5 --lora --lora-lr-mult 0.01 > logs/vlmB_lora_lowlr_fold_TFD.train.log 2>&1; echo "  low-lr LoRA train exit $? $(date)"
$PY -u src/vlmB.py score --fold fold_TFD --outdir out/vlmB_lora_lowlr > logs/vlmB_lora_lowlr_fold_TFD.score.log 2>&1; echo "  low-lr LoRA score exit $? $(date)"
echo "LORA FIX DONE $(date)"
src/run_31b_rest.sh > logs/queue_31b_rest.log 2>&1
