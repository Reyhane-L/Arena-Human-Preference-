"""E17c: why performance drops in competition-like rows: ranking quality vs decision boundary. Diagnostics only."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.metrics import roc_auc_score as AUC
from features import Data
from harness import apply_weights, macro_f1, tune_class_weights, m_logloss
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval()
P = np.load('results/oof_stage1_tv_ensemble.npz')['P']; ptv = np.load('results/e17_pcomp.npz')['ptv']
W = np.array([1, 0.9955, 2.009, 2.4553])
dec = pd.qcut(ptv, 10, labels=False)
raw = D.df[D.is_train | D.is_val].reset_index(drop=True)
rows = []
for b in range(10):
    s = dec == b; ys, Ps = y[s], P[s]
    d = ys < 2; nw = ys >= 2
    r = {'decile': b + 1, 'log loss': m_logloss(ys, Ps),
         'A-vs-B AUC (decisive)': AUC(ys[d] == 0, Ps[d, 0] / (Ps[d, 0] + Ps[d, 1])),
         'no-winner AUC': AUC(nw, Ps[:, 2] + Ps[:, 3]),
         'tie-vs-bb AUC (no winner)': AUC(ys[nw] == 2, Ps[nw, 2] / (Ps[nw, 2] + Ps[nw, 3])),
         'length alone A-vs-B AUC': AUC(ys[d] == 0, X['d_ds_tokens'].to_numpy()[s][d]),
         'median prompt tokens': float(raw.prompt_token_count[s].median()),
         'median cat_if_score': float(raw.cat_if_score[s].median()),
         'median min response tokens': float(np.minimum(raw.a_token_count, raw.b_token_count)[s].median())}
    rows.append(r)
T = pd.DataFrame(rows).set_index('decile')
# decision-boundary diagnostic in decile 10: weights re-tuned INSIDE decile 10 (nested over prompt groups) vs global weights
s = np.flatnonzero(dec == 9); ys, Ps, gs = y[s], P[s], g[s]
ug = np.unique(gs); rng = np.random.default_rng(0); fold_of_g = dict(zip(ug, rng.integers(0, 5, len(ug))))
fo = np.array([fold_of_g[x] for x in gs]); pred_local = np.empty(len(s), int)
for f in range(5):
    tr, te = fo != f, fo == f
    pred_local[te] = apply_weights(Ps[te], tune_class_weights(Ps[tr], ys[tr]))
diag = {'decile10 macro-F1 global weights': macro_f1(ys, apply_weights(Ps, W)),
        'decile10 macro-F1 weights re-tuned inside decile 10 (nested)': macro_f1(ys, pred_local),
        'decile10 macro-F1 argmax': macro_f1(ys, Ps.argmax(1)),
        'decile1-3 macro-F1 global weights': macro_f1(y[dec <= 2], apply_weights(P[dec <= 2], W))}
json.dump({'per_decile': T.round(4).reset_index().to_dict('records'), 'boundary_diag': diag}, open('results/e17_diag.json', 'w'), indent=1)
pd.set_option('display.width', 250); print(T.round(4).to_string()); print({k: round(v, 4) for k, v in diag.items()})
