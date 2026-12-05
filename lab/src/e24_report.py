"""E24 combiners and endpoints, exactly as pre-registered (results/e24_ensemble_rule.txt)."""
import sys, glob, json, itertools, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, average_precision_score as AP, roc_auc_score as AUC
sys.path.insert(0, '.')
from features import Data, SWAP_PERM
from harness import make_folds, apply_weights, tune_class_weights, macro_f1, m_logloss
from e3_pair_features import SHIFTED
from e10_cluster import fingerprint, cluster_features
D = Data('data/slim.parquet'); X, y, g, _ = D.trainval(); folds = make_folds(y, g); n = len(y)
raw = D.df[D.is_train | D.is_val].reset_index(drop=True); fpr = fingerprint(raw)
clu = np.zeros(n)
for _, te in folds: clu[te] = cluster_features(fpr[te], X.iloc[te], 'count')['clu_n_other'].to_numpy()
ld = lambda pat: np.mean([np.load(f)['P'] for f in sorted(glob.glob(pat))], 0)
P = {'v1': np.load('results/oof_stage1_tv_ensemble.npz')['P'], 'v2': ld('results/oof_e12_v2_tv_seed*.npz'),
     'xgb': ld('results/oof_e24_xgb_seed*.npz'), 'mlp': ld('results/oof_e24_mlp_seed*.npz')}
nseeds = {k: len(glob.glob(f'results/oof_e24_{k}_seed*.npz')) for k in ('xgb', 'mlp')}
fold_of = np.empty(n, int)
for k, (_, te) in enumerate(folds): fold_of[te] = k
L = {k: np.log(np.clip(v, 1e-9, 1)) for k, v in P.items()}
def norm(Z): Z = np.exp(Z - Z.max(1, keepdims=True)); return Z / Z.sum(1, keepdims=True)
grid = [w for w in itertools.product(np.round(np.arange(0, 1.01, .1), 1), repeat=2) if w[0] + w[1] <= 1.0001]
blend = lambda w, i: norm((1 - w[0] - w[1]) * L['v2'][i] + w[0] * L['xgb'][i] + w[1] * L['mlp'][i])
# C1: nested log-linear blend (weights by log loss on the other folds)
C1 = np.zeros((n, 4)); chosen = []
for k in range(5):
    rest, te = fold_of != k, fold_of == k
    best = min(grid, key=lambda w: m_logloss(y[rest], blend(w, rest)))
    chosen.append(best); C1[te] = blend(best, te)
P['C1'] = C1
# C2: nested stacker on log-probs + symmetric context, swap-averaged
ctx = np.c_[X['sum_ds_tokens'], X['cat_if_score'], clu, X['sum_word_count']]
def meta(perm):
    return np.c_[np.hstack([L[m][:, perm] for m in ('v2', 'xgb', 'mlp')]), ctx]
M0, M1 = meta(np.arange(4)), meta(SWAP_PERM)
C2 = np.zeros((n, 4))
for k in range(5):
    rest, te = fold_of != k, fold_of == k
    Ztr = np.r_[M0[rest], M1[rest]]; ytr = np.r_[y[rest], SWAP_PERM[y[rest]]]
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-9
    lr = LogisticRegression(C=1.0, max_iter=3000).fit((Ztr - mu) / sd, ytr)
    C2[te] = (lr.predict_proba((M0[te] - mu) / sd) + lr.predict_proba((M1[te] - mu) / sd)[:, SWAP_PERM]) / 2
P['C2'] = C2
# nested decision layer (identical for all)
def nested(PP):
    pred = np.empty(n, int)
    for k in range(5):
        rest, te = fold_of != k, fold_of == k
        pred[te] = apply_weights(PP[te], tune_class_weights(PP[rest], y[rest]))
    return pred
pred = {k: nested(v) for k, v in P.items()}
dom = np.load('results/e18_domain.npz'); pe, pe2 = dom['p_e'], dom['p_e2']
top_e, top_e2 = pe >= np.quantile(pe, .8), pe2 >= np.quantile(pe2, .8)
cf1 = lambda yy, pr, c: f1_score(yy, pr, labels=[c], average='macro', zero_division=0)
Mx = {'nested macro-F1': lambda i, a: macro_f1(y[i], pred[a][i]),
      'log loss': lambda i, a: m_logloss(y[i], P[a][i]),
      'macro-AUC': lambda i, a: float(np.mean([AUC(y[i] == c, P[a][i][:, c]) for c in range(4)])),
      'tie F1': lambda i, a: cf1(y[i], pred[a][i], 2), 'both_bad F1': lambda i, a: cf1(y[i], pred[a][i], 3),
      'tie AP': lambda i, a: AP(y[i] == 2, P[a][i][:, 2]), 'both_bad AP': lambda i, a: AP(y[i] == 3, P[a][i][:, 3]),
      'F1 top20% D_e': lambda i, a: macro_f1(y[i][top_e[i]], pred[a][i][top_e[i]]),
      'F1 top20% D_e2': lambda i, a: macro_f1(y[i][top_e2[i]], pred[a][i][top_e2[i]])}
allr = np.arange(n)
T = pd.DataFrame({a: {m: f(allr, a) for m, f in Mx.items()} for a in P}).T
ug, inv = np.unique(g, return_inverse=True); mem = pd.Series(np.arange(n)).groupby(inv).apply(np.array).to_numpy()
rng = np.random.default_rng(0); boots = []
comps = [(a, 'v2') for a in ('C1', 'C2', 'xgb', 'mlp', 'v1')] + [(a, 'v1') for a in ('C1', 'C2')]
for _ in range(500):
    i = np.concatenate(mem[rng.integers(0, len(ug), len(ug))])
    boots.append({(a, b, m): f(i, a) - f(i, b) for a, b in comps for m, f in Mx.items()})
B = pd.DataFrame(boots)
diff = pd.DataFrame({f'{a} - {b}': {m: f"{T.loc[a, m] - T.loc[b, m]:+.4f} [{B[(a, b, m)].quantile(.025):+.4f}, {B[(a, b, m)].quantile(.975):+.4f}]"
                                    for m in Mx} for a, b in comps})
corr = {f'{a}~{b}': float(np.corrcoef((P[a] - np.eye(4)[y]).ravel(), (P[b] - np.eye(4)[y]).ravel())[0, 1])
        for a, b in [('v2', 'xgb'), ('v2', 'mlp'), ('xgb', 'mlp')]}
out = {'seeds': nseeds, 'C1_weights_per_fold (xgb, mlp)': chosen, 'residual_correlation': corr,
       'table': T.round(4).to_dict(), 'diff': diff.to_dict()}
json.dump(out, open('results/e24_report.json', 'w'), indent=1, default=str)
pd.set_option('display.width', 250); print(out['seeds'], chosen, corr); print(T.round(4).to_string()); print(diff.to_string())
