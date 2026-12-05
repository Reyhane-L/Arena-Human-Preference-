"""E2: booster capacity / regularization with grouped early stopping (train-only grouped CV, TTA).

usage: python e2_tuning.py DATA.parquet CONFIG [CONFIG ...]     (each config cached as oof_e2_<name>.npz)
       python e2_tuning.py DATA.parquet --report
Every config is compared with the E1 100% reference (identical folds, ES holdout and seed) by paired group bootstrap.
"""
import sys, os, json, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, swap_features, swap_labels
from harness import (make_folds, run_oof, panel, GroupBootstrap, m_logloss, m_ap, m_auc, m_macro_auc,
                     save_json, RESULTS)

BASE = dict(objective="multiclass", n_estimators=4000, learning_rate=0.05, num_leaves=31, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, n_jobs=2, verbose=-1)
CONFIGS = {
    "dup_aug":       ({}, True),
    "leaves15_mcs100": (dict(num_leaves=15, min_child_samples=100), False),
    "leaves63_mcs100": (dict(num_leaves=63, min_child_samples=100), False),
    "mcs300_l2_10":  (dict(min_child_samples=300, reg_lambda=10.0), False),
    "ff05":          (dict(colsample_bytree=0.5), False),
    "extra_trees":   (dict(extra_trees=True), False),
    "lr002":         (dict(learning_rate=0.02), False),
    # stage 2: combine the directions that helped in stage 1 (lower lr, extra-trees, stronger leaf regularization)
    "comboA": (dict(learning_rate=0.02, extra_trees=True, min_child_samples=300, reg_lambda=10.0), False),
    "comboB": (dict(learning_rate=0.02, extra_trees=True, num_leaves=15, min_child_samples=100), False),
    "comboC": (dict(learning_rate=0.02, extra_trees=True, min_child_samples=300, reg_lambda=10.0,
                    colsample_bytree=0.5), False),
}


def make_fit_fn(groups_train, anti_cols, augment, seed=SEED):
    def fit_fn(m, Xtr, ytr, tr):
        g = groups_train[tr]
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(Xtr, ytr, g))
        Xa, ya, Xb, yb = Xtr.iloc[a], ytr[a], Xtr.iloc[b], ytr[b]
        if augment:   # augment inside each side so a group's mirror never crosses the ES boundary
            Xa = pd.concat([Xa, swap_features(Xa, anti_cols)]); ya = np.r_[ya, swap_labels(ya)]
            Xb = pd.concat([Xb, swap_features(Xb, anti_cols)]); yb = np.r_[yb, swap_labels(yb)]
        m.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric="multi_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        return m
    return fit_fn


def run(D, X, y, g, folds, name, params, augment, extra_cols=None, tag="e2"):
    p = {**BASE, **params}
    return run_oof(f"{tag}_{name}", lambda f: lgb.LGBMClassifier(random_state=SEED + f, **p), X, y, folds,
                   D.ANTI_COLS, fit_fn=make_fit_fn(g, D.ANTI_COLS, augment))


def compare(y, g, ref, others, bs=None):
    bs = bs or GroupBootstrap(g, B=300)
    rows = []
    for name, P in others.items():
        r = {"config": name, **{k: round(v, 4) for k, v in panel(y, P).items()
                                 if k in ("log_loss", "macro_auc", "macro_ap", "ap_tie", "ap_both_bad", "auc_tie", "auc_both_bad")}}
        for lab, met in [("d_logloss", m_logloss), ("d_ap_tie", m_ap(2)), ("d_ap_bb", m_ap(3)), ("d_macro_auc", m_macro_auc)]:
            d = bs.diff(met, y, P, ref); r[lab] = f"{d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
        rows.append(r)
    return rows


if __name__ == "__main__":
    D = Data(sys.argv[1]); X, y, g = D.train(); folds = make_folds(y, g)
    if sys.argv[2] == "--report":
        ref = np.load(os.path.join(RESULTS, f"oof_e1_esref_frac1.0_s{SEED}.npz"))["P"]
        others = {}
        for name in CONFIGS:
            p = os.path.join(RESULTS, f"oof_e2_{name}.npz")
            if os.path.exists(p):
                z = np.load(p); others[name] = z["P"]
                print(name, "n_iter", json.loads(str(z["meta"]))["n_iter"])
        rows = compare(y, g, ref, others)
        save_json(rows, "e2_report.json"); print(pd.DataFrame(rows).to_string())
    else:
        for name in sys.argv[2:]:
            t0 = time.time(); params, aug = CONFIGS[name]
            P, meta = run(D, X, y, g, folds, name, params, aug)
            print(name, round(time.time() - t0), "s", meta["n_iter"], {k: round(v, 4) for k, v in panel(y, P).items()
                  if k in ("log_loss", "macro_auc", "ap_tie", "ap_both_bad")})
