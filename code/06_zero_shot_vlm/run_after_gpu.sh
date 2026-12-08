#!/bin/zsh
# start the Gemma zero-shot test only when the DIRT and cloud-aug GPU jobs are finished
while pgrep -f "test_dirt.py predict|run_queue_cloudaug|ft.py --name" > /dev/null; do sleep 60; done
curl -s localhost:11434/api/version > /dev/null || (OLLAMA_CONTEXT_LENGTH=32768 nohup ~/Applications/Ollama.app/Contents/Resources/ollama serve > /dev/null 2>&1 &; sleep 8)
cd /Users/justin/School/experiments/ian_vlm
/Users/justin/School/.venv/bin/python -u vlm_zeroshot.py run > out_run.log 2>&1 && /Users/justin/School/.venv/bin/python vlm_zeroshot.py score > out_score.log 2>&1
echo "VLM DONE $(date)" >> out_run.log
