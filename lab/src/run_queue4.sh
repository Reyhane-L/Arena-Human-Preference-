#!/bin/sh
while pgrep -f "run_queue3.sh|replay.py spec_bonusB" >/dev/null; do sleep 15; done
python3 replay.py spec_s3c.json results/replay_s3c.ipynb > results/replay_s3c.log 2>&1
