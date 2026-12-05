"""Blend submission (v3 candidate, user-requested 2026-12-05 23:08 despite the claim rule not being met).
Blend and class weights chosen on the full train+val OOF (same procedure as v1/v2 final weights). No test split, no leaderboard."""
import sys, glob, itertools, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
from features import Data, LABELS
from harness import make_folds, tune_class_weights, apply_weights, macro_f1, m_logloss
D = Data('data/slim.parquet'); X, y, g, _ = D.trainval()
ld = lambda pat: np.mean([np.load(f)['P'] for f in sorted(glob.glob(pat))], 0)
O = {'v2': ld('results/oof_e12_v2_tv_seed*.npz'), 'xgb': ld('results/oof_e24_xgb_seed*.npz'), 'mlp': ld('results/oof_e24_mlp_seed*.npz')}
z = np.load('results/final_model_v2/competition_proba_v2.npz')
Cp = {'v2': z['P'], 'xgb': np.mean([np.load(f) for f in sorted(glob.glob('results/comp_e24_xgb_seed*.npy'))], 0),
      'mlp': np.mean([np.load(f) for f in sorted(glob.glob('results/comp_e24_mlp_seed*.npy'))], 0)}
row_id = z['row_id']
def norm(Z): Z = np.exp(Z - Z.max(1, keepdims=True)); return Z / Z.sum(1, keepdims=True)
def blend(P, w): return norm(sum(wi * np.log(np.clip(P[k], 1e-9, 1)) for k, wi in zip(('v2', 'xgb', 'mlp'), w)))
grid = [(1 - a - b, a, b) for a, b in itertools.product(np.round(np.arange(0, 1.01, .1), 1), repeat=2) if a + b <= 1.0001]
w = min(grid, key=lambda w: m_logloss(y, blend(O, w)))
Po = blend(O, w); W = tune_class_weights(Po, y); W = W / W[0]
Pc = blend(Cp, w); pred = apply_weights(Pc, W)
sub = pd.DataFrame({'row_id': row_id, 'winner': [LABELS[c] for c in pred]})
comp = pd.read_csv('data/test_features.csv', usecols=['row_id'])
assert (sub.row_id.to_numpy() == comp.row_id.to_numpy()).all() and sub.winner.isin(LABELS).all() and len(sub) == 26132
sub.to_csv('submission_v3_blend.csv', index=False)
v1 = pd.read_csv('submission_colab.csv'); v2 = pd.read_csv('results/final_model_v2/submission_v2.csv')
info = {'blend_weights (v2, xgb, mlp)': list(w), 'class_weights': W.round(4).tolist(),
        'non_nested_oof_macro_f1': macro_f1(y, apply_weights(Po, W)),
        'oof_pred_share': pd.Series(apply_weights(Po, W)).map(dict(enumerate(LABELS))).value_counts(normalize=True).reindex(LABELS).round(4).to_dict(),
        'comp_pred_share': sub.winner.value_counts(normalize=True).reindex(LABELS).round(4).to_dict(),
        'rows_changed_vs_v1': int((sub.winner != v1.winner).sum()), 'rows_changed_vs_v2': int((sub.winner != v2.winner).sum()),
        'v1_comp_pred_share': v1.winner.value_counts(normalize=True).reindex(LABELS).round(4).to_dict()}
json.dump(info, open('results/e24_submission.json', 'w'), indent=1, default=float); print(json.dumps(info, indent=1, default=float))
