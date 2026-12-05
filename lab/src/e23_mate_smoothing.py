"""E23: label-free smoothing of predictions across prompt-fingerprint mates within a file. Rule: results/e23_mate_smoothing_rule.txt"""
import sys, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score
sys.path.insert(0, '.')
from features import Data
from harness import make_folds, apply_weights, tune_class_weights, macro_f1, m_logloss
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval(); folds = make_folds(y, g)
tv = D.df[D.is_train | D.is_val].reset_index(drop=True); assert (tv.prompt_group.to_numpy() == g).all()
FP = sorted(c for c in tv.columns if c.startswith(('prompt_', 'cat_')) and c != 'prompt_group')
fp = pd.util.hash_pandas_object(tv[FP], index=False).to_numpy()
P0 = np.load('results/oof_stage1_tv_ensemble.npz')['P']
fold_of = np.empty(len(y), int)
for k, (_, te) in enumerate(folds): fold_of[te] = k
key = pd.Series([f'{a}_{b}' for a, b in zip(fold_of, fp)])
cnt = key.map(key.value_counts()).to_numpy(); has = cnt > 1
S = pd.DataFrame(P0).groupby(key.values).transform('sum').to_numpy()
M = np.where(has[:, None], (S - P0) / np.maximum(cnt - 1, 1)[:, None], P0)   # mates' mean prediction (label-free)
def smooth(a, var):
    if var == 'S1':
        Q = (1 - a) * P0 + a * M
    else:
        sym = (1 - a) * P0[:, 2:] + a * M[:, 2:]; ab = P0[:, :2] / P0[:, :2].sum(1, keepdims=True)
        Q = np.c_[ab * (1 - sym.sum(1, keepdims=True)), sym]
    return Q / Q.sum(1, keepdims=True)
grid = [0, .2, .4, .6, .8]
out = {'rows_with_mates_share': float(has.mean())}
pred = {'v1': np.empty(len(y), int)}; chosen = {}
for _, te in folds:
    rest = np.setdiff1d(np.arange(len(y)), te); pred['v1'][te] = apply_weights(P0[te], tune_class_weights(P0[rest], y[rest]))
Qs = {}
for var in ['S1', 'S2']:
    cache = {a: smooth(a, var) for a in grid}; pr = np.empty(len(y), int); chosen[var] = []
    for _, te in folds:
        rest = np.setdiff1d(np.arange(len(y)), te); best = None
        for a in grid:
            w = tune_class_weights(cache[a][rest], y[rest]); sc = macro_f1(y[rest], apply_weights(cache[a][rest], w))
            if best is None or sc > best[0] + 1e-12: best = (sc, a, w)
        pr[te] = apply_weights(cache[best[1]][te], best[2]); chosen[var].append(best[1])
    pred[var] = pr; Qs[var] = cache
out['chosen_a_per_fold'] = chosen
def panel(pr, Q=None, m=None):
    m = np.ones(len(y), bool) if m is None else m
    f = f1_score(y[m], pr[m], labels=range(4), average=None)
    r = {'macro_f1': macro_f1(y[m], pr[m]), 'f1_tie': f[2], 'f1_both_bad': f[3]}
    if Q is not None: r['log_loss'] = m_logloss(y[m], Q[m])
    return r
for var in ['v1', 'S1', 'S2']:
    Q = P0 if var == 'v1' else Qs[var][max(set(chosen[var]), key=chosen[var].count)]
    out[var] = {'all': panel(pred[var], Q), 'rows_with_mates': panel(pred[var], Q, has)}
ug, inv = np.unique(g, return_inverse=True); mem = pd.Series(np.arange(len(g))).groupby(inv).apply(np.array).to_numpy()
rng = np.random.default_rng(0); bd = {v: [] for v in ['S1', 'S2']}
for _ in range(500):
    i = np.concatenate(mem[rng.integers(0, len(ug), len(ug))])
    for v in bd: bd[v].append(macro_f1(y[i], pred[v][i]) - macro_f1(y[i], pred['v1'][i]))
out['diff_overall_CI95'] = {v: [float(np.mean(b)), float(np.quantile(b, .025)), float(np.quantile(b, .975))] for v, b in bd.items()}
json.dump(out, open('results/e23_mate_smoothing.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
