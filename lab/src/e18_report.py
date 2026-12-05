"""E18/E19 report: endpoints exactly as pre-registered (results/e18_dat_rule.txt, results/e19_appropriateness_rule.txt)."""
import sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.metrics import roc_auc_score as AUC
from features import Data
from harness import make_folds, apply_weights, tune_class_weights, macro_f1, m_logloss
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval(); folds = make_folds(y, g)
dom = np.load('results/e18_domain.npz'); pw, pe, pe2 = dom['p_w'], dom['p_e'], dom['p_e2']
arms = [a for a in ['A0', 'A1', 'A2', 'A3', 'A4'] if glob.glob(f'results/oof_e18_{a}_seed*.npz')]
P = {a: np.mean([np.load(f)['P'] for f in sorted(glob.glob(f'results/oof_e18_{a}_seed*.npz'))], 0) for a in arms}
if glob.glob('results/oof_e19_app_seed*.npz'):
    P['E19 appropriateness'] = np.mean([np.load(f)['P'] for f in sorted(glob.glob('results/oof_e19_app_seed*.npz'))], 0)
nseeds = {a: len(glob.glob(f'results/oof_e18_{a}_seed*.npz')) for a in arms}
def nested(PP, mask_fit=None):
    pred = np.empty(len(y), int)
    for _, te in folds:
        rest = np.setdiff1d(np.arange(len(y)), te)
        if mask_fit is not None: rest = rest[mask_fit[rest]]
        pred[te] = apply_weights(PP[te], tune_class_weights(PP[rest], y[rest]))
    return pred
pred = {a: nested(PP) for a, PP in P.items()}
pred_da = {a: nested(PP, pw >= np.median(pw)) for a, PP in P.items()}   # secondary: distribution-aware decision layer (D_w)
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
M = {'PRIMARY F1 top20% D_e': lambda i, a: macro_f1(y[i][top_e[i]], pred[a][i][top_e[i]]),
     'F1 top20% D_e2': lambda i, a: macro_f1(y[i][top_e2[i]], pred[a][i][top_e2[i]]),
     'F1 D_e-weighted': lambda i, a: wf1(y[i], pred[a][i], we[i]),
     'F1 overall': lambda i, a: macro_f1(y[i], pred[a][i]),
     'log loss top20% D_e': lambda i, a: m_logloss(y[i][top_e[i]], P[a][i][top_e[i]]),
     'AvB AUC top20% D_e': lambda i, a: avb(y[i][top_e[i]], P[a][i][top_e[i]]),
     'log loss overall': lambda i, a: m_logloss(y[i], P[a][i]),
     'F1 top20% D_e (DA decision layer)': lambda i, a: macro_f1(y[i][top_e[i]], pred_da[a][i][top_e[i]])}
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
json.dump({'seeds': nseeds, 'table': T.round(4).to_dict(), 'diff_vs_A0': diff.to_dict(), 'decile_curve': curve.round(4).to_dict()},
          open('results/e18_report.json', 'w'), indent=1)
pd.set_option('display.width', 250); print('seeds', nseeds); print(T.round(4).to_string()); print(diff.to_string()); print(curve.round(4).to_string())
