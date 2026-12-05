"""E14: prompt-level soft labels (label-noise modelling). Rule: results/e14_soft_labels_rule.txt
usage: python e14_soft_labels.py data/slim.parquet ARM SEED   (ARM in SL_group, SL_prior)"""
import sys, os, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, K
from harness import make_folds, tta_proba, RESULTS
from stage1_cv_trainval import PARAMS, model_seed
from e3_pair_features import SHIFTED
from e10_cluster import fingerprint, file_features
ALPHA = 0.3


def soft_targets(y, g, arm):
    """Targets for one training set. Rows in prompt groups with >=2 rows get softened targets."""
    T = np.eye(K)[y]
    s = pd.Series(g); n = s.map(s.value_counts()).to_numpy()
    rep = n >= 2
    if arm == "SL_group":
        tot = pd.DataFrame(T).groupby(g).transform("sum").to_numpy()
        loo = (tot - T) / np.maximum(n - 1, 1)[:, None]
        T[rep] = (1 - ALPHA) * T[rep] + ALPHA * loo[rep]
    elif arm == "SL_prior":
        T[rep] = (1 - ALPHA) * T[rep] + ALPHA * np.bincount(y, minlength=K) / len(y)
    return T, rep


def expand(X, y, T, rep):
    """Soft-label cross-entropy as weighted copies. Non-softened rows: one copy, weight 1."""
    keep = np.flatnonzero(~rep); idx, lab, w = [keep], [y[keep]], [np.ones(len(keep))]
    r = np.flatnonzero(rep)
    for c in range(K):
        m = r[T[r, c] > 0]; idx.append(m); lab.append(np.full(len(m), c)); w.append(T[m, c])
    idx = np.concatenate(idx)
    return X.iloc[idx], np.concatenate(lab), np.concatenate(w)


def fit_soft(X, y, g, rs, arm):
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED).split(X, y, g))
    Ta, ra = soft_targets(y[a], g[a], arm)
    Xa, ya, wa = expand(X.iloc[a], y[a], Ta, ra)
    es = lgb.LGBMClassifier(random_state=rs, **PARAMS).fit(Xa, ya, sample_weight=wa, eval_set=[(X.iloc[b], y[b])],
                                                            eval_metric="multi_logloss",
                                                            callbacks=[lgb.early_stopping(100, verbose=False)])
    n = int(round(es.best_iteration_ / 0.85))
    T, r = soft_targets(y, g, arm); Xe, ye, we = expand(X, y, T, r)
    m = lgb.LGBMClassifier(random_state=rs, **{**PARAMS, "n_estimators": n}).fit(Xe, ye, sample_weight=we)
    return m, int(es.best_iteration_), n, float(r.mean())


if __name__ == "__main__":
    D = Data(sys.argv[1]); arm, s = sys.argv[2], int(sys.argv[3])
    X, y, g = D.train(); X = X.drop(columns=SHIFTED)
    folds = make_folds(y, g); fp = fingerprint(D.df[D.is_train].reset_index(drop=True))
    X = pd.concat([X, file_features(fp, X, [te for _, te in folds], "count")], axis=1)    # identical to E10 A1_count
    P = np.zeros((len(y), K)); meta = []
    for f, (tr, te) in enumerate(folds):
        t0 = time.time()
        m, it, n, share = fit_soft(X.iloc[tr].reset_index(drop=True), y[tr], g[tr], model_seed(s, f), arm)
        P[te] = tta_proba(m, X.iloc[te], D.ANTI_COLS)
        meta.append({"fold": f, "es": it, "trees": n, "softened_share": round(share, 4), "s": round(time.time() - t0)})
        print(arm, s, meta[-1], flush=True)
    np.savez_compressed(os.path.join(RESULTS, f"oof_e14_{arm}_seed{s}.npz"), P=P, meta=str(meta))
