"""E13: declared third validation use - confirmation of v2 (clu_n_other). Rule: results/e13_val_confirmation_rule.txt"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, K
from harness import (make_folds, tta_proba, panel, GroupBootstrap, tune_class_weights, apply_weights, macro_f1, m_logloss,
                     m_ap, m_macro_auc, save_json, RESULTS)
from stage1_cv_trainval import fit_recipe
from e3_pair_features import SHIFTED
from e10_cluster import fingerprint, cluster_features
D = Data("data/slim.parquet"); X, y, g = D.train(); Xv, yv, gv = D.val()
X = X.drop(columns=SHIFTED); Xv = Xv.drop(columns=SHIFTED)
folds = make_folds(y, g)
fp_tr = fingerprint(D.df[D.is_train].reset_index(drop=True)); fp_va = fingerprint(D.df[D.is_val].reset_index(drop=True))
c = np.zeros(len(y), "float32")
for _, te in folds: c[te] = cluster_features(fp_tr[te], X.iloc[te], "count")["clu_n_other"].to_numpy()
X = X.assign(clu_n_other=c); Xv = Xv.assign(clu_n_other=cluster_features(fp_va, Xv, "count")["clu_n_other"].to_numpy())
Ps, its = [], []
for s in range(5):
    rs = SEED if s == 0 else 1000 * s
    m, it, n = fit_recipe(X, y, g, rs); its.append((it, n)); print(s, it, n, flush=True)
    Ps.append(tta_proba(m, Xv, D.ANTI_COLS))
P = np.mean(Ps, 0); P1 = np.load(os.path.join(RESULTS, "VAL_predictions_v2.npz"))["FINAL_v2"]
np.savez_compressed(os.path.join(RESULTS, "VAL_predictions_v3_clu.npz"), V2_CLU=P, iters=np.array(its))
oof = np.mean([np.load(os.path.join(RESULTS, f"oof_e10_A1_count_seed{s}.npz"))["P"] for s in (0, 1)], 0)
w = tune_class_weights(oof, y); w1 = tune_class_weights(np.load(os.path.join(RESULTS, "oof_e2b_full_refit.npz"))["P"], y)
pr, pr1 = apply_weights(P, w), apply_weights(P1, w1)
bs = GroupBootstrap(gv, B=1000)
rep = Xv["clu_n_other"].to_numpy() > 0
out = {"iters": its, "weights_v2clu": (w / w[0]).round(3).tolist(), "weights_FINAL_v2": (w1 / w1[0]).round(3).tolist(),
       "V2_CLU": panel(yv, P, pr), "FINAL_v2": panel(yv, P1, pr1), "f1_ci": bs.ci(macro_f1, yv, pr),
       "paired": {"macro_f1": bs.diff(macro_f1, yv, pr, pr1), "log_loss": bs.diff(m_logloss, yv, P, P1),
                  "macro_auc": bs.diff(m_macro_auc, yv, P, P1), "ap_tie": bs.diff(m_ap(2), yv, P, P1),
                  "ap_both_bad": bs.diff(m_ap(3), yv, P, P1)},
       "val_rows_with_repeat": int(rep.sum()),
       "repeat_rows": {"log_loss_v2clu": m_logloss(yv[rep], P[rep]), "log_loss_FINAL_v2": m_logloss(yv[rep], P1[rep]),
                       "mean_p_bb_v2clu": float(P[rep, 3].mean()), "mean_p_bb_FINAL_v2": float(P1[rep, 3].mean()), "obs_bb": float((yv[rep] == 3).mean())}}
d = out["paired"]; bb, ll = d["ap_both_bad"], d["log_loss"]
out["verdict"] = ("CONTRADICTED" if (bb["hi"] < 0 or ll["lo"] > 0) else
                  "CONFIRMED" if (bb["point"] > 0 and ll["point"] < 0) else "INCONCLUSIVE")
save_json(out, "e13_val_confirmation.json")
print({k: f"{v['point']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}]" for k, v in d.items()}); print(out["verdict"], out["f1_ci"], out["repeat_rows"], out["weights_v2clu"])
