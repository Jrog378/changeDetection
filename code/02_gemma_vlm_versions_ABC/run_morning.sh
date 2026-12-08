#!/bin/zsh
# Scores everything as it finishes and writes one text file to read in the morning. Reads no sealed data.
cd /Users/justin/School/Fall2026/changeDetection
PY=/Users/justin/School/.venv/bin/python; O=out/morning_report.txt
until [ "$(wc -l < data/gemma_answers.jsonl)" -ge 1077 ]; do sleep 60; done
{ echo "=== SEVERITY TEST (Amendment 11) $(date)"; $PY src/gemma_assist.py score; } > out/morning_1_severity.txt 2>&1
until grep -q "done fold_Boone" logs/queue_B2.log && grep -q "done fold_LCSO" logs/queue_B2.log; do sleep 60; done
{ echo "=== VERSION B, THREE AREAS $(date)"; $PY src/report.py vlmB_s1b; echo; echo "=== COMBINED WITH DINOv2 PROBE (Amendment 12)"; $PY src/combine.py; } > out/morning_2_versionB.txt 2>&1
until grep -q "QUEUE 12B REST DONE" logs/queue_12b_rest.log; do sleep 60; done
{ echo "=== GEMMA ALONE AND LORA TEST, TFD $(date)"; cat logs/queue_12b_rest.log; $PY src/report.py vlm0_48 vlmA_rescored vlmA3 vlmA2 vlmB_c_proj vlmB_c_lora
  echo; echo "--- collapse checks A3"; grep "COLLAPSE" logs/vlmA3_fold_TFD.train.log; echo "--- collapse checks A2"; grep "COLLAPSE" logs/vlmA2_fold_TFD.train.log; } > out/morning_3_gemma_alone.txt 2>&1
cat out/morning_1_severity.txt out/morning_2_versionB.txt out/morning_3_gemma_alone.txt > $O; echo "ALL DONE $(date)" >> $O
