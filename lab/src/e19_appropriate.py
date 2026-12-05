"""E19: appropriateness features. usage: python e19_appropriate.py SEED. Rule: results/e19_appropriateness_rule.txt"""
import sys, os, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
sys.path.insert(0, '.')
from features import Data, SEED, swap_features
from harness import make_folds, tta_proba, RESULTS
from stage1_cv_trainval import PARAMS, model_seed
from e3_pair_features import SHIFTED
s = int(sys.argv[1])
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval(); X = X.drop(columns=SHIFTED)
raw = D.df[D.is_train | D.is_val].reset_index(drop=True)
PCOLS = [c for c in raw.columns if c.startswith(('prompt_', 'cat_')) and c != 'prompt_group' and pd.api.types.is_numeric_dtype(raw[c])]
TARGETS = {'tokens': ('dataset_a_tokens', 'dataset_b_tokens'), 'words': ('a_word_count', 'b_word_count'),
           'bold': ('dataset_a_bold', 'dataset_b_bold'), 'lists': ('a_list_item_count', 'b_list_item_count'),
           'headers': (('dataset_a_header_h2', 'dataset_a_header_h3'), ('dataset_b_header_h2', 'dataset_b_header_h3')),
           'paragraphs': ('a_paragraph_count', 'b_paragraph_count')}
def side_value(cols):
    cols = cols if isinstance(cols, tuple) else (cols,)
    return np.log1p(raw[list(cols)].astype(float).clip(lower=0).sum(1).to_numpy())
TA = {k: side_value(a) for k, (a, b) in TARGETS.items()}; TB = {k: side_value(b) for k, (a, b) in TARGETS.items()}
Xp = raw[PCOLS].astype(float)
reg = lambda: lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=7, verbose=-1, n_jobs=2)
def expect(fit_idx, pred_idx):
    """E[T | prompt] for pred_idx, regressors trained on both responses of fit_idx."""
    out = {}
    for k in TARGETS:
        Xf = pd.concat([Xp.iloc[fit_idx], Xp.iloc[fit_idx]]); tf = np.r_[TA[k][fit_idx], TB[k][fit_idx]]
        out[k] = reg().fit(Xf, tf).predict(Xp.iloc[pred_idx])
    return out
def feats(idx, E):
    F = {}
    for k in TARGETS:
        da, db = TA[k][idx] - E[k], TB[k][idx] - E[k]
        F[f'd_absdev_{k}'] = np.abs(da) - np.abs(db)
        F[f'd_over_{k}'] = np.maximum(da, 0) - np.maximum(db, 0)
        F[f'sum_absdev_{k}'] = np.abs(da) + np.abs(db)
        F[f'min_dev_{k}'] = np.minimum(da, db); F[f'max_dev_{k}'] = np.maximum(da, db)
    return pd.DataFrame(F)
NEW_ANTI = [f'd_{t}_{k}' for k in TARGETS for t in ('absdev', 'over')]
cache = os.path.join(RESULTS, 'e19_features.parquet')
folds = make_folds(y, g)
if os.path.exists(cache):
    FE = pd.read_parquet(cache)
else:
    FE = []
    for f, (tr, te) in enumerate(folds):
        Ftr = pd.DataFrame(index=range(len(tr)))
        parts = []
        for a, b in GroupKFold(5).split(tr, groups=g[tr]):
            parts.append((b, feats(tr[b], expect(tr[a], tr[b]))))
        Ftr = pd.concat([p.set_index(pd.Index(b)) for b, p in parts]).sort_index()
        Fte = feats(te, expect(tr, te))
        Ftr['__fold'], Fte['__fold'] = f, f
        Ftr['__row'], Fte['__row'] = tr, te
        Ftr['__role'], Fte['__role'] = 'train', 'test'
        FE.append(Ftr); FE.append(Fte); print('features fold', f, flush=True)
    FE = pd.concat(FE, ignore_index=True); FE.to_parquet(cache)
NEW = [c for c in FE.columns if not c.startswith('__')]
P = np.zeros((len(y), 4)); meta = []
for f, (tr, te) in enumerate(folds):
    t0 = time.time(); rs = model_seed(s, f)
    Ftr = FE[(FE.__fold == f) & (FE.__role == 'train')].set_index('__row').loc[tr, NEW].reset_index(drop=True)
    Fte = FE[(FE.__fold == f) & (FE.__role == 'test')].set_index('__row').loc[te, NEW].reset_index(drop=True)
    Xt = pd.concat([X.iloc[tr].reset_index(drop=True), Ftr], axis=1); yt, gt = y[tr], g[tr]
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED).split(Xt, yt, gt))
    es = lgb.LGBMClassifier(random_state=rs, **PARAMS).fit(Xt.iloc[a], yt[a], eval_set=[(Xt.iloc[b], yt[b])],
          eval_metric='multi_logloss', callbacks=[lgb.early_stopping(100, verbose=False)])
    n = int(round(es.best_iteration_ / 0.85))
    m = lgb.LGBMClassifier(random_state=rs, **{**PARAMS, 'n_estimators': n}).fit(Xt, yt)
    Xte = pd.concat([X.iloc[te].reset_index(drop=True), Fte], axis=1)
    P[te] = tta_proba(m, Xte, D.ANTI_COLS + NEW_ANTI)
    meta.append({'fold': f, 'es': int(es.best_iteration_), 'trees': n, 's': round(time.time() - t0)}); print('E19', s, meta[-1], flush=True)
np.savez_compressed(os.path.join(RESULTS, f'oof_e19_app_seed{s}.npz'), P=P, meta=str(meta))
