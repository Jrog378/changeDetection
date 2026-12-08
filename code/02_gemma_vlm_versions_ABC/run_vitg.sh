#!/bin/zsh
# PLAN Amendment 21: frozen DINOv2 ViT-g/14 linear probe. Weights are fetched now; the GPU work waits for the queue.
PY=/Users/justin/School/.venv/bin/python
CD=/Users/justin/school/Fall2026/changeDetection
cd /Users/justin/School/experiments/ian_dino_layers
$PY -c "import timm; timm.create_model('vit_giant_patch14_reg4_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224); print('weights ready')" 2>&1 | tail -1
until grep -q "QUEUE 31B REST DONE" $CD/logs/queue_31b_rest.log; do sleep 30; done
echo "start $(date)"
BACKBONE=vg $PY -u tokens.py > $CD/logs/vitg_tokens.log 2>&1; echo "  tokens exit $? $(date)"
BACKBONE=vg $PY -u lp.py > $CD/logs/vitg_lp.log 2>&1; echo "  lp_vg exit $? $(date)"
BACKBONE=vg $PY -u lp.py --extra B > $CD/logs/vitg_lp_LB.log 2>&1; echo "  lp_LB_vg exit $? $(date)"
$PY $CD/src/vitg_compare.py > $CD/out/vitg_compare.txt 2>&1; echo "  compare exit $? $(date)"
echo "VITG DONE $(date)"
