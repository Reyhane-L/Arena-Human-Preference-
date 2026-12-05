#!/bin/sh
while pgrep -f "run_queue4.sh|replay.py spec_s3c|replay.py spec_bonusB" >/dev/null; do sleep 15; done
python3 replay.py spec_s5.json results/replay_s5.ipynb > results/replay_s5.log 2>&1
