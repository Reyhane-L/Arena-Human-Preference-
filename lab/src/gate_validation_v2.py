"""Declared SECOND validation check, for the corrected pipeline FINAL_v2 (the first check revealed the ES data-loss
confound). FINAL_v2 = comboA on shift-robust columns, 5 seeds, each refit on 100% of TRAIN with
n_trees = (that seed's grouped-ES best iteration on train, from the first gate fit) / 0.85. Weights: diagonal,
tuned on the TRAIN OOF of the same recipe (oof_e2b_full_refit). Compared with NB_BOOSTER on validation."""
import sys, os, json
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, K
from harness import tta_proba, panel, GroupBootstrap, tune_class_weights, apply_weights, macro_f1, m_logloss, m_ap, m_macro_auc, save_json, RESULTS
from e2_tuning import CONFIGS, BASE
from e3_pair_features import SHIFTED
D = Data(sys.argv[1]); X, y, g = D.train(); Xv, yv, gv = D.val()
z = dict(np.load(os.path.join(RESULTS, "VAL_predictions.npz")))
iters = z["final_iters"]; p = {**BASE, **CONFIGS["comboA"][0]}; Ps = []
for s in range(5):
    q = dict(p); q["n_estimators"] = int(round(iters[s] / 0.85)); rs = SEED if s == 0 else 1000 * s
    m = lgb.LGBMClassifier(random_state=rs, **q).fit(X.drop(columns=SHIFTED), y)
    Ps.append(tta_proba(m, Xv.drop(columns=SHIFTED), D.ANTI_COLS))
P2 = np.mean(Ps, 0); np.savez_compressed(os.path.join(RESULTS, "VAL_predictions_v2.npz"), FINAL_v2=P2)
w2 = tune_class_weights(np.load(os.path.join(RESULTS, "oof_e2b_full_refit.npz"))["P"], y)
wnb = tune_class_weights(np.load(os.path.join(RESULTS, "oof_gate_nb_booster.npz"))["P"], y)
pr2, prn = apply_weights(P2, w2), apply_weights(z["NB_BOOSTER"], wnb)
bs = GroupBootstrap(gv, B=1000)
out = {"weights_v2": (w2 / w2[0]).round(3).tolist(), "FINAL_v2": panel(yv, P2, pr2), "NB": panel(yv, z["NB_BOOSTER"], prn),
       "f1_ci_v2": bs.ci(macro_f1, yv, pr2),
       "paired_v2_vs_NB": {"macro_f1": bs.diff(macro_f1, yv, pr2, prn), "log_loss": bs.diff(m_logloss, yv, P2, z["NB_BOOSTER"]),
                           "macro_auc": bs.diff(m_macro_auc, yv, P2, z["NB_BOOSTER"]), "ap_tie": bs.diff(m_ap(2), yv, P2, z["NB_BOOSTER"]),
                           "ap_both_bad": bs.diff(m_ap(3), yv, P2, z["NB_BOOSTER"])}}
out["confusion_v2"] = pd.crosstab(yv, pr2).reindex(index=range(K), columns=range(K), fill_value=0).values.tolist()
save_json(out, "gate_validation_v2.json")
keys = ["log_loss", "macro_auc", "macro_f1", "accuracy", "auc_tie", "ap_tie", "auc_both_bad", "ap_both_bad", "f1_tie", "f1_both_bad", "prec_tie", "rec_tie", "prec_both_bad", "rec_both_bad"]
print(pd.DataFrame({"FINAL_v2": {k: round(out["FINAL_v2"][k], 4) for k in keys}, "NB": {k: round(out["NB"][k], 4) for k in keys}}).to_string())
print({k: f"{v['point']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}]" for k, v in out["paired_v2_vs_NB"].items()}, out["weights_v2"], out["f1_ci_v2"], out["confusion_v2"])
