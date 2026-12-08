#!/bin/zsh
# Hold the Gemma-alone queue between jobs until the severity test has finished, so no more than
# two heavy jobs overlap. The job already running (untrained scoring) is not touched.
cd /Users/justin/School/Fall2026/changeDetection
kill -STOP 88110; echo "held queue 88110 $(date)"
while pgrep -f "gemma_assist.py run" >/dev/null; do sleep 15; done
kill -CONT 88110; echo "released queue 88110 $(date)"
# afterwards: log memory every 5 minutes so any squeeze is visible in the morning
while pgrep -f "src/vlm" >/dev/null; do echo "$(date +%H:%M) $(memory_pressure | tail -1 | grep -o '[0-9]*%') free, jobs: $(pgrep -f 'python -u src/vlm' | wc -l | tr -d ' ')"; sleep 300; done
