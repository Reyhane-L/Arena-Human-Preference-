"""E18 step 2: distribution-aware training arms. usage: python e18_dat.py ARM SEED. Rule: results/e18_dat_rule.txt"""
import sys, os, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit
sys.path.insert(0, '.')
from features import Data, SEED
from harness import make_folds, tta_proba, RESULTS
from stage1_cv_trainval import PARAMS, model_seed
from e3_pair_features import SHIFTED
arm, s = sys.argv[1], int(sys.argv[2])
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval(); X = X.drop(columns=SHIFTED)
dom = np.load('results/e18_domain.npz'); pw = dom['p_w']
if arm == 'A4':
    X = X.assign(domain_logit=np.log(pw / (1 - pw)).astype('float32'))
folds = make_folds(y, g)


def weights(idx):
    odds = pw[idx] / (1 - pw[idx])
    if arm == 'A1':
        w = np.sqrt(odds); w = np.minimum(w, np.quantile(w, .995))
    elif arm == 'A2':
        w = np.minimum(odds, np.quantile(odds, .99))
    elif arm == 'A3':
        w = (pw[idx] >= np.median(pw[idx])).astype(float)
    else:
        w = np.ones(len(idx))
    return w / w[w > 0].mean()


P = np.zeros((len(y), 4)); meta = []
for f, (tr, te) in enumerate(folds):
    t0 = time.time(); rs = model_seed(s, f)
    w = weights(tr); keep = tr[w > 0]; w = w[w > 0]                 # A3 drops the less competition-like half
    Xt, yt, gt = X.iloc[keep].reset_index(drop=True), y[keep], g[keep]
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED).split(Xt, yt, gt))
    es = lgb.LGBMClassifier(random_state=rs, **PARAMS).fit(
        Xt.iloc[a], yt[a], sample_weight=w[a], eval_set=[(Xt.iloc[b], yt[b])], eval_sample_weight=[w[b]],
        eval_metric='multi_logloss', callbacks=[lgb.early_stopping(100, verbose=False)])
    n = int(round(es.best_iteration_ / 0.85))
    m = lgb.LGBMClassifier(random_state=rs, **{**PARAMS, 'n_estimators': n}).fit(Xt, yt, sample_weight=w)
    if arm == 'A4':   # domain_logit is swap-symmetric (scores were symmetrised), so TTA leaves it unchanged
        Xte = X.iloc[te]; from features import swap_features
        P[te] = (m.predict_proba(Xte) + m.predict_proba(swap_features(Xte, D.ANTI_COLS))[:, [1, 0, 2, 3]]) / 2
    else:
        P[te] = tta_proba(m, X.iloc[te], D.ANTI_COLS)
    meta.append({'fold': f, 'train_rows': len(keep), 'es': int(es.best_iteration_), 'trees': n, 's': round(time.time() - t0)})
    print(arm, s, meta[-1], flush=True)
np.savez_compressed(os.path.join(RESULTS, f'oof_e18_{arm}_seed{s}.npz'), P=P, meta=str(meta))
