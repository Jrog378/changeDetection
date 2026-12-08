#!/bin/zsh
# PLAN Amendment 23: fine-tuned DINOv2 ViT-g/14 (LP-FT), twins of ft and ft_ES.
PY=/Users/justin/School/.venv/bin/python
CD=/Users/justin/school/Fall2026/changeDetection
cd /Users/justin/School/experiments/ian_dino_layers
echo "start $(date)"
BACKBONE=vg $PY -u ft.py --name ft_vg > out/ft_vg.log 2>&1; echo "  ft_vg exit $? $(date)"
BACKBONE=vg $PY -u ft.py --name ft_ES_vg --channels S > out/ft_ES_vg.log 2>&1; echo "  ft_ES_vg exit $? $(date)"
$PY $CD/src/ftvg_compare.py > $CD/out/ftvg_compare.txt 2>&1; echo "  compare exit $? $(date)"
echo "FTVG DONE $(date)"
