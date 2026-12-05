"""E1: information ceiling, learning curve and minority recognizability (train-only grouped CV).

usage:  python e1_learning_curve.py DATA.parquet --frac 0.25      (one learning-curve point; cached)
        python e1_learning_curve.py DATA.parquet --report          (assemble report from caches)

Reference model ("ES-ref"): LightGBM multiclass, notebook booster() settings (lr 0.05, 31 leaves, subsample 0.8,
colsample 0.8) but the tree count is chosen by early stopping on a GROUPED inner holdout (15% of the fold's
training prompt groups), max 3000 trees. Predictions are swap-symmetrized (TTA). No swap augmentation here.
Learning-curve fractions subsample whole prompt groups of each fold's training part; evaluation rows are
always the full held-out fold, so every fraction is scored on the same 64.8k OOF rows (paired comparisons).
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, K, LABELS
from harness import (make_folds, run_oof, panel, precision_at_top, recall_at_precision, GroupBootstrap,
                     nested_decision, m_logloss, m_ap, m_auc, m_macro_auc, save_json, RESULTS)
from sklearn.model_selection import GroupShuffleSplit

FRACS = [0.125, 0.25, 0.5, 1.0]
LGB_PARAMS = dict(objective="multiclass", n_estimators=3000, learning_rate=0.05, num_leaves=31, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, n_jobs=2, verbose=-1)


def es_fit_factory(groups_train, frac, seed):
    """Returns fit_fn(model, Xtr, ytr, tr_idx): subsample groups to `frac`, grouped inner ES holdout."""
    def fit_fn(m, Xtr, ytr, tr):
        g = groups_train[tr]
        rng = np.random.default_rng(seed)
        ug = np.unique(g)
        keep_g = rng.choice(ug, int(round(frac * len(ug))), replace=False) if frac < 1 else ug
        keep = np.isin(g, keep_g)
        Xk, yk, gk = Xtr[keep], ytr[keep], g[keep]
        inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        a, b = next(inner.split(Xk, yk, gk))
        m.fit(Xk.iloc[a], yk[a], eval_set=[(Xk.iloc[b], yk[b])], eval_metric="multi_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        return m
    return fit_fn


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--frac", type=float)
    ap.add_argument("--seed", type=int, default=SEED); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    D = Data(a.data); X, y, g = D.train(); folds = make_folds(y, g)
    if a.frac is not None:
        name = f"e1_esref_frac{a.frac}_s{a.seed}"
        P, meta = run_oof(name, lambda f: lgb.LGBMClassifier(random_state=a.seed + f, **LGB_PARAMS), X, y, folds,
                          D.ANTI_COLS, fit_fn=es_fit_factory(g, a.frac, a.seed))
        print(name, {k: round(v, 4) for k, v in panel(y, P).items() if k in
                     ("log_loss", "macro_auc", "macro_ap", "auc_tie", "ap_tie", "auc_both_bad", "ap_both_bad")}, meta)
        return
    if a.report:
        report(D, X, y, g, folds)


def report(D, X, y, g, folds):
    bs = GroupBootstrap(g, B=500)
    out = {"n_train_rows": int(len(y)), "fold_sizes": [int(len(te)) for _, te in folds], "curve": []}
    Ps = {}
    for fr in FRACS:
        p = os.path.join(RESULTS, f"oof_e1_esref_frac{fr}_s{SEED}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p); Ps[fr] = z["P"]; meta = json.loads(str(z["meta"]))
        row = {"frac": fr, "approx_train_rows_per_fit": int(round(fr * 0.85 * 0.8 * len(y))),
               "n_iter": meta["n_iter"], **{k: v for k, v in panel(y, Ps[fr]).items()}}
        out["curve"].append(row)
    if 1.0 in Ps and 0.5 in Ps:
        A, B_ = Ps[1.0], Ps[0.5]
        out["delta_100_vs_50"] = {
            "log_loss": bs.diff(m_logloss, y, A, B_), "macro_auc": bs.diff(m_macro_auc, y, A, B_),
            "ap_tie": bs.diff(m_ap(2), y, A, B_), "ap_both_bad": bs.diff(m_ap(3), y, A, B_),
            "auc_tie": bs.diff(m_auc(2), y, A, B_), "auc_both_bad": bs.diff(m_auc(3), y, A, B_)}
    if 1.0 in Ps:
        P = Ps[1.0]
        pred, w = nested_decision(P, y, folds)
        out["ref_nested_decision"] = {"weights_mean": w.tolist(), **panel(y, P, pred)}
        out["ref_argmax"] = panel(y, P)
        out["precision_at_top"] = precision_at_top(y, P[:, 2], 2) + precision_at_top(y, P[:, 3], 3)
        nd = (y >= 2).astype(int)
        out["precision_at_top_nowinner"] = precision_at_top(nd * 2, P[:, 2] + P[:, 3], 2)
        for r in out["precision_at_top_nowinner"]:
            r["class"] = "no-winner (tie or both_bad)"
        out["recall_at_2x_prior"] = {}
        for c in (2, 3):
            pi = np.mean(y == c)
            out["recall_at_2x_prior"][LABELS[c]] = dict(zip(("recall", "n_flagged"), recall_at_precision(y, P[:, c], c, 2 * pi)))
        out["ci_ref"] = {"ap_tie": bs.ci(m_ap(2), y, P), "ap_both_bad": bs.ci(m_ap(3), y, P),
                         "auc_tie": bs.ci(m_auc(2), y, P), "auc_both_bad": bs.ci(m_auc(3), y, P),
                         "log_loss": bs.ci(m_logloss, y, P)}
        out["ci_nested_f1"] = {}
        for c in (2, 3):
            pi = np.mean(y == c); triv = 2 * pi / (1 + pi)
            f1c = lambda yy, pp, c=c: (lambda tp, npred, npos: 2 * tp / (npred + npos))(
                np.sum((yy == c) & (pp == c)), np.sum(pp == c), np.sum(yy == c))
            out["ci_nested_f1"][LABELS[c]] = {**bs.ci(f1c, y, pred), "trivial": triv}
        out["ci_nested_f1"]["macro_f1"] = bs.ci(lambda yy, pp: __import__("harness").macro_f1(yy, pp), y, pred)
    save_json(out, "e1_report.json")
    print(json.dumps(out, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
