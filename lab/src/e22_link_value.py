"""E22b: how much would linking be WORTH if it were allowed? Simulated entirely inside train+val (own labels only).
For rows whose prompt recurs (prompt_group size > 1), add the leave-one-out mean label of the OTHER rows with the same
prompt (the information a train->competition link would transfer) to the v1 OOF probabilities, via a small stacker
evaluated with grouped CV. The gain on linked rows x the fraction of competition rows that could be linked bounds the
overall value. No competition data is used here."""
import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, '.')
from features import Data
from harness import make_folds, apply_weights, tune_class_weights, macro_f1, m_logloss
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval(); folds = make_folds(y, g)
P0 = np.load('results/oof_stage1_tv_ensemble.npz')['P']
grp = pd.Series(g); n = grp.map(grp.value_counts()).to_numpy()
# realistic link key: the label-free feature fingerprint (what could actually be matched in the competition file)
tv = D.df[D.is_train | D.is_val].reset_index(drop=True)
FP = sorted(c for c in tv.columns if c.startswith(('prompt_', 'cat_')) and c != 'prompt_group')
key = sys.argv[1] if len(sys.argv) > 1 else 'prompt_group'
gk = g if key == 'prompt_group' else pd.util.hash_pandas_object(tv[FP], index=False).to_numpy()
ks = pd.Series(gk); n = ks.map(ks.value_counts()).to_numpy()
Y = np.eye(4)[y]; S = pd.DataFrame(Y).groupby(gk).transform('sum').to_numpy()
mate = np.where(n[:, None] > 1, (S - Y) / np.maximum(n - 1, 1)[:, None], np.nan)
L = n > 1
idx = np.flatnonzero(L)
Z0 = np.log(np.clip(P0[idx], 1e-6, 1)); Z1 = np.c_[Z0, mate[idx], np.log(n[idx] - 1)]
fold_of = np.empty(len(y), int)
for k, (_, te) in enumerate(folds): fold_of[te] = k
fl = fold_of[idx]
res = {'link_key': key}; PRED = {}
for name, Z in [('v1 only', Z0), ('v1 + prompt-mate labels', Z1)]:
    Q = np.zeros((len(idx), 4))
    for k in range(5):
        tr, te = fl != k, fl == k
        Q[te] = LogisticRegression(C=1.0, max_iter=3000).fit(Z[tr], y[idx][tr]).predict_proba(Z[te])
    pred = np.empty(len(idx), int)
    for k in range(5):
        tr, te = fl != k, fl == k
        pred[te] = apply_weights(Q[te], tune_class_weights(Q[tr], y[idx][tr]))
    PRED[name] = pred
    res[name] = {'macro_f1': macro_f1(y[idx], pred), 'log_loss': m_logloss(y[idx], Q),
                 'f1_tie': None, 'f1_both_bad': None}
    from sklearn.metrics import f1_score
    f = f1_score(y[idx], pred, average=None, labels=range(4)); res[name]['f1_tie'], res[name]['f1_both_bad'] = f[2], f[3]
# paired group bootstrap of the difference
ug, inv = np.unique(g[idx], return_inverse=True)
mem = pd.Series(np.arange(len(idx))).groupby(inv).apply(np.array).to_numpy()
rng = np.random.default_rng(0); bd = []
for _ in range(500):
    i = np.concatenate(mem[rng.integers(0, len(ug), len(ug))])
    bd.append(macro_f1(y[idx][i], PRED['v1 + prompt-mate labels'][i]) - macro_f1(y[idx][i], PRED['v1 only'][i]))
res['diff_macro_f1_CI95'] = [float(np.quantile(bd, .025)), float(np.quantile(bd, .975))]
res['rows_with_recurring_prompt'] = int(L.sum()); res['share_trainval'] = float(L.mean())
json.dump(res, open(f'results/e22_link_value_{key}.json', 'w'), indent=1); print(json.dumps(res, indent=1))
