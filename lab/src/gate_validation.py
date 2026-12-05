"""Confirmation gate: the ONE validation evaluation of the frozen pipeline vs baselines (test is not touched).

Pipelines (all trained on TRAIN only, swap-symmetrised by TTA; decision weights from each pipeline's own
TRAIN OOF predictions, never from validation):
  NB_BOOSTER : notebook cell-84 booster() (LightGBM, 400 trees, lr 0.05, no early stopping), 1 seed
  ES_REF     : E1 reference (same params, grouped early stopping), 1 seed
  FINAL      : comboA on shift-robust columns, grouped early stopping, 5 seeds; diagonal weights
usage: python gate_validation.py DATA.parquet oof_nb | fit | report
"""
import sys, os, json, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, K, LABELS
from harness import (make_folds, run_oof, tta_proba, panel, GroupBootstrap, tune_class_weights, apply_weights,
                     macro_f1, m_logloss, m_ap, m_macro_auc, save_json, RESULTS)
from e2_tuning import CONFIGS, BASE, make_fit_fn
from e1_learning_curve import LGB_PARAMS, es_fit_factory
from e3_pair_features import SHIFTED

NB = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.8, n_jobs=2, verbose=-1)

if __name__ == "__main__":
    D = Data(sys.argv[1]); X, y, g = D.train(); folds = make_folds(y, g); step = sys.argv[2]
    XR = X.drop(columns=SHIFTED)
    if step == "oof_nb":
        run_oof("gate_nb_booster", lambda f: lgb.LGBMClassifier(random_state=SEED, **NB), X, y, folds, D.ANTI_COLS)
    elif step == "fit":
        Xv, yv, gv = D.val(); XvR = Xv.drop(columns=SHIFTED); allidx = np.arange(len(y)); P = {}
        t0 = time.time()
        m = lgb.LGBMClassifier(random_state=SEED, **NB).fit(X, y); P["NB_BOOSTER"] = tta_proba(m, Xv, D.ANTI_COLS)
        m = es_fit_factory(g, 1.0, SEED)(lgb.LGBMClassifier(random_state=SEED, **LGB_PARAMS), X, y, allidx)
        P["ES_REF"] = tta_proba(m, Xv, D.ANTI_COLS)
        p = {**BASE, **CONFIGS["comboA"][0]}; fit = make_fit_fn(g, D.ANTI_COLS, False); Ps, iters = [], []
        for s in range(5):     # seed 0 = SEED (as e3 shift_robust), 1..4 as e8
            rs = SEED if s == 0 else 1000 * s
            m = fit(lgb.LGBMClassifier(random_state=rs, **p), XR, y, allidx); iters.append(m.best_iteration_)
            Ps.append(tta_proba(m, XvR, D.ANTI_COLS))
        P["FINAL"] = np.mean(Ps, 0)
        np.savez_compressed(os.path.join(RESULTS, "VAL_predictions.npz"), **P, final_iters=np.array(iters))
        print("fit done", round(time.time() - t0), "s; FINAL iters", iters)
    elif step == "report":
        Xv, yv, gv = D.val(); z = np.load(os.path.join(RESULTS, "VAL_predictions.npz"))
        oof = {"NB_BOOSTER": "oof_gate_nb_booster.npz", "ES_REF": f"oof_e1_esref_frac1.0_s{SEED}.npz",
               "FINAL": "oof_FINAL_ranker.npz"}
        bs = GroupBootstrap(gv, B=1000); out = {"n_val": int(len(yv)), "pipelines": {}, "paired_vs_NB": {}}
        preds = {}
        for name, f in oof.items():
            w = tune_class_weights(np.load(os.path.join(RESULTS, f))["P"], y)     # weights from TRAIN OOF only
            Pv = z[name]; preds[name] = apply_weights(Pv, w)
            pn = panel(yv, Pv, preds[name])
            out["pipelines"][name] = {"weights": (w / w[0]).round(3).tolist(), **pn,
                                      "macro_f1_ci": bs.ci(macro_f1, yv, preds[name]),
                                      "argmax_macro_f1": macro_f1(yv, Pv.argmax(1))}
            out["pipelines"][name]["confusion"] = pd.crosstab(yv, preds[name]).reindex(index=range(K), columns=range(K), fill_value=0).values.tolist()
        for name in ("ES_REF", "FINAL"):
            out["paired_vs_NB"][name] = {
                "macro_f1": bs.diff(macro_f1, yv, preds[name], preds["NB_BOOSTER"]),
                "log_loss": bs.diff(m_logloss, yv, z[name], z["NB_BOOSTER"]),
                "macro_auc": bs.diff(m_macro_auc, yv, z[name], z["NB_BOOSTER"]),
                "ap_tie": bs.diff(m_ap(2), yv, z[name], z["NB_BOOSTER"]),
                "ap_both_bad": bs.diff(m_ap(3), yv, z[name], z["NB_BOOSTER"])}
        out["paired_FINAL_vs_ES_REF"] = {"macro_f1": bs.diff(macro_f1, yv, preds["FINAL"], preds["ES_REF"]),
                                         "log_loss": bs.diff(m_logloss, yv, z["FINAL"], z["ES_REF"])}
        save_json(out, "gate_validation.json")
        keys = ["log_loss", "macro_auc", "macro_ap", "macro_f1", "argmax_macro_f1", "accuracy", "auc_tie", "ap_tie",
                "ap_lift_tie", "auc_both_bad", "ap_both_bad", "ap_lift_both_bad", "prec_tie", "rec_tie", "f1_tie",
                "f1_minus_trivial_tie", "prec_both_bad", "rec_both_bad", "f1_both_bad", "f1_minus_trivial_both_bad",
                "pred_share_tie", "pred_share_both_bad"]
        print(pd.DataFrame({n: {k: round(v[k], 4) for k in keys} for n, v in out["pipelines"].items()}).to_string())
        print(json.dumps({k: out[k] for k in ("paired_vs_NB", "paired_FINAL_vs_ES_REF")}, indent=1, default=float))
        print({n: v["weights"] for n, v in out["pipelines"].items()}, {n: v["macro_f1_ci"] for n, v in out["pipelines"].items()})
