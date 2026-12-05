"""E4 (alternative A2): fair re-test of specialist heads for tie and both_bad.

Heads: binary LightGBM (comboA-style regularisation, own grouped early stopping) on swap-INVARIANT inputs
(SYM + CTX + |d|, shift-robust drop applied), so each head is exactly invariant without TTA.
Combination (swap-equivariant by construction): z_c = log P_flat_c for c in {A,B};
z_c = log P_flat_c + a_c * logit(h_c) + b_c for c in {tie, both_bad}; softmax(z). (a, b) fitted by NLL on 4 OOF
folds and applied to the 5th (nested). Compared with the frozen ranker by paired group bootstrap.
"""
import sys, os, json, time
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.optimize import minimize
from sklearn.model_selection import GroupShuffleSplit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, K
from harness import make_folds, panel, GroupBootstrap, save_json, RESULTS, macro_f1
from e2_tuning import compare
from e3_pair_features import SHIFTED
from e6_decision import nested

HEAD = dict(objective="binary", n_estimators=4000, learning_rate=0.02, num_leaves=31, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, extra_trees=True, min_child_samples=300, reg_lambda=10.0, n_jobs=2, verbose=-1)


def head_oof(Xi, y, g, folds, cls, name):
    path = os.path.join(RESULTS, f"oof_e4_head_{name}.npz")
    if os.path.exists(path):
        return np.load(path)["p"]
    p = np.zeros(len(y)); t = (y == cls).astype(int)
    for f, (tr, te) in enumerate(folds):
        a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(tr, t[tr], g[tr]))
        m = lgb.LGBMClassifier(random_state=SEED + f, **HEAD).fit(
            Xi.iloc[tr[a]], t[tr[a]], eval_set=[(Xi.iloc[tr[b]], t[tr[b]])],
            callbacks=[lgb.early_stopping(100, verbose=False)])
        p[te] = m.predict_proba(Xi.iloc[te])[:, 1]
        print(f"  head {name} fold {f} iters {m.best_iteration_}", flush=True)
    np.savez_compressed(path, p=p); return p


def combine(theta, LP, H):
    Z = LP.copy(); Z[:, 2] += theta[0] * H[:, 0] + theta[2]; Z[:, 3] += theta[1] * H[:, 1] + theta[3]
    Z -= Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)


def fit_theta(LP, H, y):
    nll = lambda th: -np.mean(np.log(combine(th, LP, H)[np.arange(len(y)), y] + 1e-12))
    return minimize(nll, np.zeros(4), method="L-BFGS-B").x


if __name__ == "__main__":
    D = Data(sys.argv[1]); X, y, g = D.train(); folds = make_folds(y, g)
    X = X.drop(columns=SHIFTED)
    inv_cols = [c for c in X.columns if c not in D.ANTI_COLS]
    Xi = pd.concat([X[inv_cols], X[D.ANTI_COLS].abs().add_prefix("abs_")], axis=1)
    t0 = time.time()
    h_t = head_oof(Xi, y, g, folds, 2, "tie"); h_b = head_oof(Xi, y, g, folds, 3, "both_bad")
    print("heads", round(time.time() - t0), "s")
    P = np.load(os.path.join(RESULTS, "oof_FINAL_ranker.npz"))["P"]
    LP = np.log(np.clip(P, 1e-12, 1)); lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    H = np.c_[lg(h_t), lg(h_b)]
    Pc = np.zeros_like(P); thetas = []
    for tr, te in folds:
        th = fit_theta(LP[tr], H[tr], y[tr]); Pc[te] = combine(th, LP[te], H[te]); thetas.append(th)
    np.savez_compressed(os.path.join(RESULTS, "oof_e4_stacked.npz"), P=Pc)
    bs = GroupBootstrap(g, B=300)
    rows = compare(y, g, P, {"flat+specialists": Pc}, bs)
    from harness import _auc, _ap
    out = {"head_alone": {"auc_tie": _auc(y == 2, h_t), "ap_tie": _ap(y == 2, h_t),
                          "auc_bb": _auc(y == 3, h_b), "ap_bb": _ap(y == 3, h_b)},
           "flat_alone": {"auc_tie": _auc(y == 2, P[:, 2]), "ap_tie": _ap(y == 2, P[:, 2]),
                          "auc_bb": _auc(y == 3, P[:, 3]), "ap_bb": _ap(y == 3, P[:, 3])},
           "theta_mean": np.mean(thetas, 0).round(3).tolist(), "compare": rows}
    pf, _ = nested(Pc, y, folds, "diag"); p0, _ = nested(P, y, folds, "diag")
    out["nested_f1"] = {"stacked": macro_f1(y, pf), "flat": macro_f1(y, p0), "diff": bs.diff(macro_f1, y, pf, p0)}
    save_json(out, "e4_report.json"); print(json.dumps(out, indent=1, default=float))
