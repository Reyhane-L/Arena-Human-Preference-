#!/bin/sh
while pgrep -f "^python3 -$" >/dev/null; do sleep 10; done
python3 - > results/bonusB_ideas2.log 2>&1 <<'PY'
import warnings; warnings.filterwarnings("ignore")
from nbshim import full_ns, nb_cell
ns = full_ns(); ns["X_train"] = ns["X_train"]; exec(open('cellB1_tune_threshold.py').read(), ns); exec(nb_cell(199), ns)
exec(open('cellB_ideas2.py').read(), ns)
PY
python3 replay.py spec_s3a.json results/replay_s3a.ipynb > results/replay_s3a.log 2>&1
