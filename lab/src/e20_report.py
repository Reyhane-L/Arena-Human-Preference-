"""E20 report: endpoints exactly as pre-registered (results/e20_ssl_rule.txt), same machinery as e18_report.py."""
import sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.metrics import roc_auc_score as AUC, f1_score
from features import Data
from harness import make_folds, apply_weights, tune_class_weights, macro_f1, m_logloss
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval(); folds = make_folds(y, g)
dom = np.load('results/e18_domain.npz'); pe, pe2 = dom['p_e'], dom['p_e2']
seeds = sorted({int(f.split('seed')[1][0]) for f in glob.glob('results/oof_e20_B1_seed*.npz')})
P = {'A0': np.mean([np.load(f'results/oof_e18_A0_seed{s}.npz')['P'] for s in seeds], 0)}
for a in ['B1', 'B2', 'B3']:
    P[a] = np.mean([np.load(f'results/oof_e20_{a}_seed{s}.npz')['P'] for s in seeds], 0)
def nested(PP):
    pred = np.empty(len(y), int)
    for _, te in folds:
        rest = np.setdiff1d(np.arange(len(y)), te); pred[te] = apply_weights(PP[te], tune_class_weights(PP[rest], y[rest]))
    return pred
pred = {a: nested(PP) for a, PP in P.items()}
top_e, top_e2 = pe >= np.quantile(pe, .8), pe2 >= np.quantile(pe2, .8)
we = pe / (1 - pe); we = np.minimum(we, np.quantile(we, .99))
def wf1(yy, pr, w):
    f = []
    for c in range(4):
        tp = w[(pr == c) & (yy == c)].sum(); fp = w[(pr == c) & (yy != c)].sum(); fn = w[(pr != c) & (yy == c)].sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0)
    return float(np.mean(f))
def avb(yy, PP):
    d = yy < 2; return AUC(yy[d] == 0, PP[d, 0] / (PP[d, 0] + PP[d, 1]))
def cf1(yy, pr, c): return f1_score(yy, pr, labels=[c], average='macro', zero_division=0)
M = {'PRIMARY F1 top20% D_e': lambda i, a: macro_f1(y[i][top_e[i]], pred[a][i][top_e[i]]),
     'F1 top20% D_e2': lambda i, a: macro_f1(y[i][top_e2[i]], pred[a][i][top_e2[i]]),
     'F1 D_e-weighted': lambda i, a: wf1(y[i], pred[a][i], we[i]),
     'F1 overall': lambda i, a: macro_f1(y[i], pred[a][i]),
     'log loss top20% D_e': lambda i, a: m_logloss(y[i][top_e[i]], P[a][i][top_e[i]]),
     'AvB AUC top20% D_e': lambda i, a: avb(y[i][top_e[i]], P[a][i][top_e[i]]),
     'log loss overall': lambda i, a: m_logloss(y[i], P[a][i]),
     'F1 tie top20% D_e': lambda i, a: cf1(y[i][top_e[i]], pred[a][i][top_e[i]], 2),
     'F1 both_bad top20% D_e': lambda i, a: cf1(y[i][top_e[i]], pred[a][i][top_e[i]], 3)}
allr = np.arange(len(y))
T = pd.DataFrame({a: {m: f(allr, a) for m, f in M.items()} for a in P}).T
ug, inv = np.unique(g, return_inverse=True); mem = pd.Series(np.arange(len(g))).groupby(inv).apply(np.array).to_numpy()
rng = np.random.default_rng(0); boots = []
for _ in range(500):
    i = np.concatenate(mem[rng.integers(0, len(ug), len(ug))])
    boots.append({(a, m): f(i, a) - f(i, 'A0') for a in P if a != 'A0' for m, f in M.items()})
B = pd.DataFrame(boots)
diff = pd.DataFrame({a: {m: f"{T.loc[a, m] - T.loc['A0', m]:+.4f} [{B[(a, m)].quantile(.025):+.4f}, {B[(a, m)].quantile(.975):+.4f}]"
                         for m in M} for a in P if a != 'A0'})
dec = pd.qcut(pe, 10, labels=False)
curve = pd.DataFrame({a: [macro_f1(y[dec == k], pred[a][dec == k]) for k in range(10)] for a in P}, index=range(1, 11))
# mechanism diagnostic: how noisy would confident pseudo-labels be in the competition-like region?
diag = [json.load(open(f'results/e20_diag_seed{s}.json')) for s in seeds]
A0s = np.load(f'results/oof_e18_A0_seed{seeds[0]}.npz')['P']; hard = np.empty(len(y), int); conf = np.empty(len(y))
for k, (_, te) in enumerate(folds):
    Q = A0s[te] * np.array(diag[0]['teacher_w'][k]); Q = Q / Q.sum(1, keepdims=True); hard[te] = Q.argmax(1); conf[te] = Q.max(1)
sub = top_e & (conf >= np.median(conf[top_e]))
mech = {'pseudo_label_precision_top20_confident_half': float((hard[sub] == y[sub]).mean()),
        'pseudo_label_precision_by_class': {c: float((y[sub][hard[sub] == k] == k).mean()) for k, c in enumerate(['model_a', 'model_b', 'tie', 'both_bad'])},
        'pseudo_label_mix_B1_seed0_fold_mean': np.mean(diag[0]['pseudo_mix_B1'], 0).round(0).tolist(),
        'teacher_weights_seed0': diag[0]['teacher_w'],
        'B3_dropped_fold0': diag[0]['dropped_B3'][0],
        'B3_dropped_all_folds': sorted({c for d in diag for fl in d['dropped_B3'] for c in fl})}
json.dump({'seeds': seeds, 'table': T.round(4).to_dict(), 'diff_vs_A0': diff.to_dict(), 'decile_curve': curve.round(4).to_dict(),
           'mechanism': mech}, open('results/e20_report.json', 'w'), indent=1)
pd.set_option('display.width', 250); print('seeds', seeds); print(T.round(4).to_string()); print(diff.to_string())
print(curve.round(4).to_string()); print(json.dumps(mech, indent=1))
