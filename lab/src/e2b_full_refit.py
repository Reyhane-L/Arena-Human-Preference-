"""E2b: remove the early-stopping data loss. Each fold: n_trees = (that fold's ES best iteration) / 0.85
(rule fixed a priori: trees scale with the 1/0.85 larger training set), then refit comboA on 100% of the fold's
training rows. Shift-robust columns, seed SEED -> paired with oof_e3_shift_robust (same seed, ES on 85%)
and with the notebook booster OOF."""
import sys, os, json
import numpy as np, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED
from harness import make_folds, run_oof, GroupBootstrap, m_logloss, m_ap, m_macro_auc, panel, nested_decision, macro_f1, save_json, RESULTS
from e2_tuning import CONFIGS, BASE
from e3_pair_features import SHIFTED
D = Data(sys.argv[1]); X, y, g = D.train(); folds = make_folds(y, g); X = X.drop(columns=SHIFTED)
iters = json.loads(str(np.load(os.path.join(RESULTS, "oof_e3_shift_robust.npz"))["meta"]))["n_iter"]
p = {**BASE, **CONFIGS["comboA"][0]}
def mk(f):
    q = dict(p); q["n_estimators"] = int(round(iters[f] / 0.85)); return lgb.LGBMClassifier(random_state=SEED + f, **q)
P, _ = run_oof("e2b_full_refit", mk, X, y, folds, D.ANTI_COLS)
es = np.load(os.path.join(RESULTS, "oof_e3_shift_robust.npz"))["P"]; nb = np.load(os.path.join(RESULTS, "oof_gate_nb_booster.npz"))["P"]
bs = GroupBootstrap(g, B=300); out = {"iters_es": iters, "panel": {k: panel(y, P)[k] for k in ("log_loss", "macro_auc", "ap_tie", "ap_both_bad")}}
for nm, R in (("vs_ES85", es), ("vs_NB", nb)):
    out[nm] = {k: bs.diff(m, y, P, R) for k, m in (("log_loss", m_logloss), ("macro_auc", m_macro_auc), ("ap_tie", m_ap(2)), ("ap_both_bad", m_ap(3)))}
    a, _ = nested_decision(P, y, folds); b, _ = nested_decision(R, y, folds); out[nm]["nested_f1"] = bs.diff(macro_f1, y, a, b)
save_json(out, "e2b_report.json")
for nm in ("vs_ES85", "vs_NB"):
    print(nm, {k: f"{v['point']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}]" for k, v in out[nm].items()})
print(out["panel"])
