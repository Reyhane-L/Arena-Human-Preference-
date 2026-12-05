"""E18 step 1: cross-fitted, swap-symmetrised domain scores. D_w (training weights) vs C_w; D_e and D_e2 (evaluation)
vs C_e. Features only. Rule: results/e18_dat_rule.txt"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr
sys.path.insert(0, '.')
from features import Data, swap_features
from harness import make_folds
from e3_pair_features import SHIFTED
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval(); X = X.drop(columns=SHIFTED)
comp = pd.read_csv('data/test_features.csv'); Xc = D.featurize(comp.drop(columns=['row_id']), D.columns).drop(columns=SHIFTED)
rng = np.random.default_rng(2026); half = rng.random(len(Xc)) < 0.5
Cw, Ce = Xc[half].reset_index(drop=True), Xc[~half].reset_index(drop=True)
folds = make_folds(y, g)
sw = lambda Z: swap_features(Z, D.ANTI_COLS)
def lgbm(seed, leaves, col):
    return lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=leaves, colsample_bytree=col,
                                      subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1, n_jobs=2)
makers = {'p_w': (lgbm(11, 31, 0.8), Cw), 'p_e': (lgbm(22, 63, 0.5), Ce),
          'p_e2': (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)), Ce)}
out = {}
for name, (mk, C) in makers.items():
    p = np.zeros(len(y))
    for k, (tr, te) in enumerate(folds):
        A = pd.concat([X.iloc[tr], C], ignore_index=True); t = np.r_[np.zeros(len(tr)), np.ones(len(C))]
        m = mk().fit(A, t)
        Xte = X.iloc[te]
        p[te] = (m.predict_proba(Xte)[:, 1] + m.predict_proba(sw(Xte))[:, 1]) / 2
    out[name] = p; print(name, 'done', np.quantile(p, [.1, .5, .9, .99]).round(3), flush=True)
np.savez_compressed('results/e18_domain.npz', **out, half=half)
print('spearman p_w vs p_e', round(spearmanr(out['p_w'], out['p_e'])[0], 3), '| p_e vs p_e2', round(spearmanr(out['p_e'], out['p_e2'])[0], 3))
top_w = out['p_w'] >= np.quantile(out['p_w'], .8); top_e = out['p_e'] >= np.quantile(out['p_e'], .8)
print('overlap of top-20% sets (w vs e):', round((top_w & top_e).sum() / top_e.sum(), 3))
