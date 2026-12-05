"""E17b: does performance fall on training rows that look like competition rows?
Adversarial classifier (features only) train+val vs competition, cross-fitted; out-of-fold macro-F1 of the final models
by comp-similarity decile, fixed final weights. Reporting only: nothing here is used to choose a model.
Class proportions of the bins are deliberately NOT reported (no estimate of competition class mix)."""
import sys, glob, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, '.')
from features import Data, LABELS
from harness import apply_weights, macro_f1
from e3_pair_features import SHIFTED
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval(); X = X.drop(columns=SHIFTED)
comp = pd.read_csv('data/test_features.csv'); Xc = D.featurize(comp.drop(columns=['row_id']), D.columns).drop(columns=SHIFTED)
A = pd.concat([X, Xc], ignore_index=True); t = np.r_[np.zeros(len(X)), np.ones(len(Xc))].astype(int)
grp = np.r_[g.astype(str), np.array([f'comp{i}' for i in range(len(Xc))])]
p = np.zeros(len(A))
for k, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(A, t, grp)):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, colsample_bytree=0.8, subsample=0.8,
                           subsample_freq=1, random_state=42, verbose=-1, n_jobs=2).fit(A.iloc[a], t[a])
    p[b] = m.predict_proba(A.iloc[b])[:, 1]
auc = roc_auc_score(t, p); ptv, pc = p[:len(X)], p[len(X):]
imp = pd.Series(m.booster_.feature_importance('gain'), index=A.columns).sort_values(ascending=False)
W = np.array([1, 0.9955, 2.009, 2.4553])
P = {'v1': np.load('results/oof_stage1_tv_ensemble.npz')['P'],
     'v2': np.mean([np.load(f)['P'] for f in sorted(glob.glob('results/oof_e12_v2_tv_seed*.npz'))], 0)}
Pc = np.load('results/final_model/competition_proba_lab.npz')['P']
dec = pd.qcut(ptv, 10, labels=False, duplicates='drop')
ug, inv = np.unique(g, return_inverse=True)
rows = []
rng = np.random.default_rng(0)
for b in range(dec.max() + 1):
    s = np.flatnonzero(dec == b); r = {'decile': b + 1, 'n': len(s), 'mean P(comp)': ptv[s].mean()}
    for name, PP in P.items():
        pr = apply_weights(PP[s], W); r[f'{name} macro-F1'] = macro_f1(y[s], pr)
        if name == 'v1':
            from sklearn.metrics import f1_score
            f = f1_score(y[s], pr, labels=range(4), average=None)
            r.update({f'v1 F1 {LABELS[c]}': f[c] for c in range(4)})
            r.update({f'v1 pred share {LABELS[c]}': np.mean(pr == c) for c in (2, 3)})
            # prompt-group bootstrap CI for this bin
            gs = pd.Series(np.arange(len(s))).groupby(inv[s]).apply(np.array).to_numpy()
            bs = [macro_f1(y[s][j], pr[j]) for j in (np.concatenate(gs[rng.integers(0, len(gs), len(gs))]) for _ in range(300))]
            r['v1 CI'] = (round(np.quantile(bs, .025), 4), round(np.quantile(bs, .975), 4))
    rows.append(r)
T = pd.DataFrame(rows).set_index('decile')
prc = apply_weights(Pc, W)
out = {'adversarial_auc_258cols': auc, 'top_shift_features': imp.head(12).round(0).to_dict(),
       'P(comp) on competition rows, quantiles 10/50/90': np.quantile(pc, [.1, .5, .9]).round(3).tolist(),
       'share of competition rows with P(comp) above the max decile edge of train rows': float(np.mean(pc > np.quantile(ptv, .9))),
       'competition predicted share tie/both_bad (v1)': [float(np.mean(prc == 2)), float(np.mean(prc == 3))],
       'competition mean max-prob (v1)': float(Pc.max(1).mean()), 'train+val OOF mean max-prob (v1)': float(P['v1'].max(1).mean()),
       'deciles': T.round(4).reset_index().astype(str).to_dict('records')}
json.dump(out, open('results/e17_shift.json', 'w'), indent=1, default=str)
np.savez_compressed('results/e17_pcomp.npz', ptv=ptv, pc=pc)
pd.set_option('display.width', 250)
print(json.dumps({k: v for k, v in out.items() if k != 'deciles'}, indent=1, default=str))
print(T.round(4).to_string())
