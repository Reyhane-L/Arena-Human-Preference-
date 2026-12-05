"""E17a: sampling noise of macro-F1 on a public leaderboard of about 7,840 rows (30% of 26,132).
Uses train+val OOF predictions (no test split). Rows drawn with replacement; prompt groups ignored (slight underestimate)."""
import sys, glob, json, numpy as np
sys.path.insert(0, '.')
from features import Data
from harness import apply_weights, macro_f1
D = Data('data/slim.parquet'); X, y, g, isval = D.trainval()
W = np.array([1, 0.9955, 2.009, 2.4553])
P1 = np.load('results/oof_stage1_tv_ensemble.npz')['P']
P2 = np.mean([np.load(f)['P'] for f in sorted(glob.glob('results/oof_e12_v2_tv_seed*.npz'))], 0)
P1s0 = np.load('results/oof_stage1_tv_seed0.npz')['P']
pr = {'v1': apply_weights(P1, W), 'v2': apply_weights(P2, W), 'v1 seed0 only': apply_weights(P1s0, W),
      'v1 argmax': P1.argmax(1)}
n, B, rng = 7840, 2000, np.random.default_rng(0)
idx = rng.integers(0, len(y), (B, n))
f = {k: np.array([macro_f1(y[i], v[i]) for i in idx]) for k, v in pr.items()}
out = {k: {'full': macro_f1(y, pr[k]), 'sd_at_7840': float(f[k].std())} for k in pr}
for a, b in [('v2', 'v1'), ('v1 seed0 only', 'v1')]:
    d = f[a] - f[b]
    out[f'{a} - {b}'] = {'full_diff': macro_f1(y, pr[a]) - macro_f1(y, pr[b]), 'sd_of_diff_at_7840': float(d.std()),
                         'labels_differ': float(np.mean(pr[a] != pr[b]))}
json.dump(out, open('results/e17_noise.json', 'w'), indent=1)
for k, v in out.items(): print(k, {kk: round(vv, 4) for kk, vv in v.items()})
