"""E24 members on the v2 feature set. usage: python e24_members.py xgb|mlp SEED [final]. Rule: results/e24_ensemble_rule.txt
cv mode writes results/oof_e24_{kind}_seed{s}.npz. final mode fits on all train+val and predicts the competition file
(results/comp_e24_{kind}_seed{s}.npy); it is only used if a combiner qualifies."""
import sys, os, json, time, numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
sys.path.insert(0, '.')
from features import Data, SEED, K, swap_features, SWAP_PERM
from harness import make_folds, RESULTS
from e3_pair_features import SHIFTED
from e10_cluster import fingerprint, cluster_features
kind, s = sys.argv[1], int(sys.argv[2]); final = len(sys.argv) > 3 and sys.argv[3] == 'final'
D = Data('data/slim.parquet'); m_tv = D.is_train | D.is_val
X, y, g, _ = D.trainval(); X = X.drop(columns=SHIFTED)
raw = D.df[m_tv].reset_index(drop=True); fpr = fingerprint(raw); folds = make_folds(y, g)
clu = np.zeros(len(y), 'float32')
for _, te in folds: clu[te] = cluster_features(fpr[te], X.iloc[te], 'count')['clu_n_other'].to_numpy()
X = X.assign(clu_n_other=clu)
ANTI = [c for c in D.ANTI_COLS if c in X.columns]
sw = lambda Z: swap_features(Z, ANTI)


def es_split(gtr):
    return next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED).split(np.zeros(len(gtr)), groups=gtr))


def fit_xgb(Xt, yt, gt, rs):
    import xgboost as xgb
    p = dict(objective='multi:softprob', num_class=K, tree_method='hist', max_depth=6, eta=0.03, min_child_weight=20,
             subsample=0.8, colsample_bytree=0.6, reg_lambda=10, eval_metric='mlogloss', nthread=2, seed=rs)
    a, b = es_split(gt)
    bst = xgb.train(p, xgb.DMatrix(Xt.iloc[a], yt[a]), 5000, evals=[(xgb.DMatrix(Xt.iloc[b], yt[b]), 'v')],
                    early_stopping_rounds=100, verbose_eval=False)
    n = int(round((bst.best_iteration + 1) / 0.85))
    full = xgb.train(p, xgb.DMatrix(Xt, yt), n)
    return (lambda Z: full.predict(xgb.DMatrix(Z))), {'es': bst.best_iteration + 1, 'trees': n}


def fit_mlp(Xt, yt, gt, rs):
    import torch, torch.nn as nn
    torch.manual_seed(rs); torch.set_num_threads(2); rng = np.random.default_rng(rs)
    lo, hi = Xt.quantile(0.005), Xt.quantile(0.995)
    def prep(Z):
        Z = Z.clip(lo, hi, axis=1); return Z
    Zt = prep(Xt); mu, sd = Zt.mean(), Zt.std().replace(0, 1)
    def enc(Z): return torch.tensor(((prep(Z) - mu) / sd).to_numpy(np.float32))
    a, b = es_split(gt)
    Xa = pd.concat([Xt.iloc[a], sw(Xt.iloc[a])], ignore_index=True); ya = np.r_[yt[a], SWAP_PERM[yt[a]]]
    Ta, Ya = enc(Xa), torch.tensor(ya); Tb, Tbs, yb = enc(Xt.iloc[b]), enc(sw(Xt.iloc[b])), yt[b]
    net = nn.Sequential(nn.Linear(Ta.shape[1], 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 256), nn.ReLU(),
                        nn.Dropout(0.3), nn.Linear(256, K))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4); lossf = nn.CrossEntropyLoss()
    def predict(T, Ts):
        net.eval()
        with torch.no_grad():
            P = torch.softmax(net(T), 1).numpy(); Ps = torch.softmax(net(Ts), 1).numpy()
        return (P + Ps[:, SWAP_PERM]) / 2
    best, best_state, bad, ep = np.inf, None, 0, 0
    for ep in range(60):
        net.train(); perm = torch.tensor(rng.permutation(len(Ya)))
        for i in range(0, len(perm), 512):
            idx = perm[i:i + 512]; opt.zero_grad(); lossf(net(Ta[idx]), Ya[idx]).backward(); opt.step()
        Pb = predict(Tb, Tbs); ll = -np.mean(np.log(np.clip(Pb[np.arange(len(yb)), yb], 1e-12, 1)))
        if ll < best - 1e-5:
            best, bad = ll, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}; best_ep = ep + 1
        else:
            bad += 1
            if bad >= 5: break
    net.load_state_dict(best_state)
    return (lambda Z: predict(enc(Z), enc(sw(Z)))), {'best_epoch': best_ep, 'val_ll': round(float(best), 4)}


fit = fit_xgb if kind == 'xgb' else fit_mlp
rs0 = (SEED if s == 0 else 1000 * s)
if not final:
    P = np.zeros((len(y), K)); meta = []
    for f, (tr, te) in enumerate(folds):
        t0 = time.time(); pred, info = fit(X.iloc[tr].reset_index(drop=True), y[tr], g[tr], rs0 + f)
        Pt = pred(X.iloc[te])
        if kind == 'xgb':   # TTA for the tree model (the MLP's predict already averages over the swap)
            Pt = (Pt + pred(sw(X.iloc[te]))[:, SWAP_PERM]) / 2
        P[te] = Pt; meta.append({'fold': f, **info, 's': round(time.time() - t0)}); print(kind, s, meta[-1], flush=True)
    np.savez_compressed(os.path.join(RESULTS, f'oof_e24_{kind}_seed{s}.npz'), P=P, meta=json.dumps(meta))
else:
    comp = pd.read_csv('data/test_features.csv')
    Xc = D.featurize(comp.drop(columns=['row_id']), D.columns).drop(columns=SHIFTED)
    fpc = fingerprint(comp); Xc = Xc.assign(clu_n_other=cluster_features(fpc, Xc, 'count')['clu_n_other'].to_numpy())[X.columns]
    pred, info = fit(X, y, g, rs0 + 100)
    Pc = pred(Xc)
    if kind == 'xgb': Pc = (Pc + pred(sw(Xc))[:, SWAP_PERM]) / 2
    np.save(os.path.join(RESULTS, f'comp_e24_{kind}_seed{s}.npy'), Pc); print('final', kind, s, info)
