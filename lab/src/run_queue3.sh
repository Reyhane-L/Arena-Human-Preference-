#!/bin/sh
while pgrep -f "replay.py spec_s3b" >/dev/null; do sleep 15; done
python3 replay.py spec_bonusB.json results/replay_bonusB.ipynb > results/replay_bonusB.log 2>&1
