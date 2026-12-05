"""E20: semi-supervised / unsupervised adaptation with unlabelled competition rows (C_w half only).
usage: python e20_ssl.py SEED. Rule: results/e20_ssl_rule.txt"""
import sys, os, time, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit
sys.path.insert(0, '.')
from features import Data, SEED
from harness import make_folds, tta_proba, apply_weights, tune_class_weights, RESULTS
from stage1_cv_trainval import PARAMS, model_seed
from e3_pair_features import SHIFTED
s = int(sys.argv[1])
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval(); X = X.drop(columns=SHIFTED)
comp = pd.read_csv('data/test_features.csv')
Xc = D.featurize(comp.drop(columns=['row_id']), D.columns).drop(columns=SHIFTED)
half = np.load('results/e18_domain.npz')['half']
Cw = Xc[half].reset_index(drop=True)[X.columns]          # only C_w is ever touched
del comp, Xc
ANTI = [c for c in D.ANTI_COLS if c in X.columns]
folds = make_folds(y, g)
A0 = np.load(f'results/oof_e18_A0_seed{s}.npz')['P']


def fit(Xl, yl, gl, rs, Xp=None, yp=None, wp=None, cols=None):
    """v1 recipe; pseudo rows (Xp, yp, wp) join the training part only, early stopping on labelled rows."""
    cols = list(Xl.columns) if cols is None else cols
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED).split(Xl, yl, gl))
    Xa, ya, wa = Xl.iloc[a][cols], yl[a], np.ones(len(a))
    if Xp is not None:
        Xa = pd.concat([Xa, Xp[cols]], ignore_index=True); ya = np.r_[ya, yp]; wa = np.r_[wa, wp]
    es = lgb.LGBMClassifier(random_state=rs, **PARAMS).fit(
        Xa, ya, sample_weight=wa, eval_set=[(Xl.iloc[b][cols], yl[b])],
        eval_metric='multi_logloss', callbacks=[lgb.early_stopping(100, verbose=False)])
    n = int(round(es.best_iteration_ / 0.85))
    Xf, yf, wf = Xl[cols], yl, np.ones(len(yl))
    if Xp is not None:
        Xf = pd.concat([Xf, Xp[cols]], ignore_index=True); yf = np.r_[yf, yp]; wf = np.r_[wf, wp]
    m = lgb.LGBMClassifier(random_state=rs, **{**PARAMS, 'n_estimators': n}).fit(Xf, yf, sample_weight=wf)
    return m, es, b, n


P = {k: np.zeros((len(y), 4)) for k in ['B0', 'B1', 'B2', 'B3']}
meta = []; diag = {'pseudo_mix_B1': [], 'teacher_w': [], 'dropped_B3': []}
for f, (tr, te) in enumerate(folds):
    t0 = time.time(); rs = model_seed(s, f)
    Xl, yl, gl = X.iloc[tr].reset_index(drop=True), y[tr], g[tr]
    # teacher = A0
    m0, es0, b0, n0 = fit(Xl, yl, gl, rs)
    P['B0'][te] = tta_proba(m0, X.iloc[te], ANTI)
    assert np.allclose(P['B0'][te], A0[te], atol=1e-10), 'teacher does not reproduce A0'
    w = tune_class_weights(tta_proba(es0, Xl.iloc[b0], ANTI), yl[b0])
    Q = tta_proba(m0, Cw, ANTI) * w; Q = Q / Q.sum(1, keepdims=True)
    # B1 hard self-training
    conf = Q.max(1); keep = conf >= np.median(conf)
    yp1 = Q.argmax(1)[keep]
    m1, *_ = fit(Xl, yl, gl, rs, Cw[keep].reset_index(drop=True), yp1, np.full(keep.sum(), 0.5))
    P['B1'][te] = tta_proba(m1, X.iloc[te], ANTI)
    # B2 soft, sharpened (T = 0.5)
    q = Q ** 2; q = q / q.sum(1, keepdims=True)
    Xp2 = pd.concat([Cw] * 4, ignore_index=True); yp2 = np.repeat(np.arange(4), len(Cw)); wp2 = 0.5 * q.T.reshape(-1)
    nz = wp2 > 1e-6
    m2, *_ = fit(Xl, yl, gl, rs, Xp2[nz].reset_index(drop=True), yp2[nz], wp2[nz])
    P['B2'][te] = tta_proba(m2, X.iloc[te], ANTI)
    # B3 shift-driver pruning
    adv = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, colsample_bytree=0.8, subsample=0.8,
                             subsample_freq=1, random_state=11, verbose=-1, n_jobs=2, importance_type='gain')
    adv.fit(pd.concat([Xl, Cw], ignore_index=True), np.r_[np.zeros(len(Xl)), np.ones(len(Cw))])
    drop = list(pd.Series(adv.feature_importances_, index=X.columns).nlargest(15).index)
    cols = [c for c in X.columns if c not in drop]
    m3, *_ = fit(Xl, yl, gl, rs, cols=cols)
    P['B3'][te] = tta_proba(m3, X.iloc[te][cols], [c for c in ANTI if c in cols])
    diag['pseudo_mix_B1'].append(np.bincount(yp1, minlength=4).tolist()); diag['teacher_w'].append(w.round(3).tolist())
    diag['dropped_B3'].append(drop)
    meta.append({'fold': f, 'teacher_trees': n0, 'n_pseudo_B1': int(keep.sum()), 's': round(time.time() - t0)})
    print(s, meta[-1], 'mix', diag['pseudo_mix_B1'][-1], 'w', diag['teacher_w'][-1], flush=True)
for k in ['B1', 'B2', 'B3']:
    np.savez_compressed(os.path.join(RESULTS, f'oof_e20_{k}_seed{s}.npz'), P=P[k], meta=str(meta))
json.dump({'meta': meta, **diag}, open(os.path.join(RESULTS, f'e20_diag_seed{s}.json'), 'w'), indent=1)
