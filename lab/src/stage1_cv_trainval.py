"""Stage 1 (approved 2026-11-30 23:11): grouped 5-fold CV on TRAIN + VAL with the frozen recipe, to obtain the
final decision weights from OOF predictions. Test rows are never loaded into this script's data.

Recipe (identical to FINAL_v2, which passed the declared validation check):
  features   : X_all minus SHIFTED (user_tokens, assistant_tokens_total, assistant_token_ratio) -> 258 cols
  model      : LightGBM multiclass, BASE + comboA (lr 0.02, extra_trees, min_child_samples 300, reg_lambda 10,
               31 leaves, subsample 0.8 freq 1, colsample 0.8, early-stop patience 100, max 4000 trees)
  trees      : grouped early stopping on a 15% inner holdout of the fold's training prompt groups
               (GroupShuffleSplit random_state=42) -> best_iter; refit on 100% of fold-train with round(best_iter/0.85)
  symmetry   : TTA (average with swapped prediction, SWAP_PERM)
  seeds      : 5; model random_state = (42 if s == 0 else 1000*s) + fold
  folds      : StratifiedGroupKFold(5, shuffle=True, random_state=42) over train+val prompt groups
usage: python stage1_cv_trainval.py DATA.parquet SEED_INDEX [...]   |   --report
"""
import sys, os, json, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, K, LABELS
from harness import (make_folds, tta_proba, panel, GroupBootstrap, tune_class_weights, apply_weights, macro_f1,
                     nested_decision, save_json, RESULTS)
from e2_tuning import CONFIGS, BASE
from e3_pair_features import SHIFTED

PARAMS = {**BASE, **CONFIGS["comboA"][0]}
N_SEEDS = 5
model_seed = lambda s, f: (SEED if s == 0 else 1000 * s) + f


def fit_recipe(X, y, g, rs):
    """Frozen training procedure: grouped ES on 15% holdout -> refit on 100% with best_iter/0.85 trees."""
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED).split(X, y, g))
    es = lgb.LGBMClassifier(random_state=rs, **PARAMS).fit(
        X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(100, verbose=False)])
    n = int(round(es.best_iteration_ / 0.85))
    final = lgb.LGBMClassifier(random_state=rs, **{**PARAMS, "n_estimators": n}).fit(X, y)
    return final, int(es.best_iteration_), n


if __name__ == "__main__":
    D = Data(sys.argv[1]); X, y, g, isval = D.trainval(); X = X.drop(columns=SHIFTED)
    folds = make_folds(y, g)
    if sys.argv[2] != "--report":
        for s in map(int, sys.argv[2:]):
            path = os.path.join(RESULTS, f"oof_stage1_tv_seed{s}.npz")
            if os.path.exists(path):
                print("cached", s); continue
            P = np.zeros((len(y), K)); meta = []
            for f, (tr, te) in enumerate(folds):
                t0 = time.time()
                m, it, n = fit_recipe(X.iloc[tr], y[tr], g[tr], model_seed(s, f))
                P[te] = tta_proba(m, X.iloc[te], D.ANTI_COLS)
                meta.append({"fold": f, "es_best_iter": it, "refit_trees": n, "s": round(time.time() - t0)})
                print(s, meta[-1], flush=True)
            np.savez_compressed(path, P=P, meta=json.dumps(meta))
    else:
        Ps = [np.load(os.path.join(RESULTS, f"oof_stage1_tv_seed{s}.npz")) for s in range(N_SEEDS)]
        metas = [json.loads(str(z["meta"])) for z in Ps]
        P = np.mean([z["P"] for z in Ps], 0)
        np.savez_compressed(os.path.join(RESULTS, "oof_stage1_tv_ensemble.npz"), P=P)
        w = tune_class_weights(P, y)                                   # FINAL decision weights (all OOF rows)
        pred_nested, _ = nested_decision(P, y, folds)                  # honest estimate of the weights' performance
        w_train_only = tune_class_weights(np.load(os.path.join(RESULTS, "oof_e2b_full_refit.npz"))["P"], D.train()[1])
        bs = GroupBootstrap(g, B=500)
        pn_all = panel(y, P, apply_weights(P, w)); pn_nest = panel(y, P, pred_nested)
        out = {
            "n_rows": int(len(y)), "n_train_rows": int((~isval).sum()), "n_val_rows": int(isval.sum()),
            "class_counts": np.bincount(y, minlength=K).tolist(), "fold_sizes": [int(len(te)) for _, te in folds],
            "final_weights_raw": w.tolist(), "final_weights_normalised": (w / w[0]).round(4).tolist(),
            "train_only_weights_normalised": (w_train_only / w_train_only[0]).round(4).tolist(),
            "seed_meta": metas,
            "single_seed_vs_ensemble": {f"seed{s}": {k: panel(y, Ps[s]["P"])[k] for k in ("log_loss", "macro_auc")}
                                        for s in range(N_SEEDS)},
            "ensemble_oof": {k: v for k, v in pn_nest.items()},
            "nested_macro_f1_ci": bs.ci(macro_f1, y, pred_nested),
            "non_nested_macro_f1": pn_all["macro_f1"],
            "argmax_macro_f1": macro_f1(y, P.argmax(1)),
            "by_origin_nested": {nm: {k: panel(y[m], P[m], pred_nested[m])[k] for k in
                                      ("log_loss", "macro_auc", "macro_f1", "f1_tie", "f1_both_bad", "ap_tie", "ap_both_bad")}
                                 for nm, m in (("train_rows", ~isval), ("val_rows", isval))},
            "confusion_nested": pd.crosstab(y, pred_nested).reindex(index=range(K), columns=range(K), fill_value=0).values.tolist(),
        }
        save_json(out, "stage1_cv_trainval.json")
        print(json.dumps({k: out[k] for k in out if k not in ("seed_meta", "ensemble_oof")}, indent=1, default=float))
        keys = ["log_loss", "macro_auc", "macro_ap", "macro_f1", "accuracy"] + \
               [f"{m}_{c}" for c in LABELS for m in ("auc", "ap", "ap_lift", "prec", "rec", "f1", "f1_minus_trivial", "pred_share")]
        print(pd.Series({k: round(pn_nest[k], 4) for k in keys}).to_string())
        print("trees per seed/fold:", [[m["refit_trees"] for m in mt] for mt in metas])
