#!/bin/zsh
# Single HRC test read (PLAN Addendum 6), after the agent's GPU use ends.
while pgrep -f "agent.py propose" > /dev/null; do sleep 20; done
cd /Users/justin/School/experiments/hrc_dinov2
echo "start dino test $(date)" > out/test_run.log
/Users/justin/School/.venv/bin/python hrc_dino.py test --i-mean-it >> out/test_run.log 2>&1 || { echo "DINO TEST FAILED" >> out/test_run.log; exit 1; }
echo "start yolo test $(date)" >> out/test_run.log
cd /Users/justin/School/Fall2026 && ~/miniconda3/bin/python test_yolo_cloud.py >> /Users/justin/School/experiments/hrc_dinov2/out/test_run.log 2>&1 || { echo "YOLO TEST FAILED" >> /Users/justin/School/experiments/hrc_dinov2/out/test_run.log; exit 1; }
cd /Users/justin/School/experiments/hrc_dinov2 && /Users/justin/School/.venv/bin/python joint_test.py >> out/test_run.log 2>&1
echo "TEST DONE $(date)" >> out/test_run.log
