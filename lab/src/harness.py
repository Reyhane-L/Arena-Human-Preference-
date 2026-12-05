"""E0: training-only grouped-CV harness, metric panel, paired group bootstrap, OOF caching.

Protocol (agreed 2026-11-30):
  * all selection / tuning on grouped 5-fold CV inside TRAIN (StratifiedGroupKFold, SEED=42);
  * validation is touched only at confirmation gates; test only by the final report;
  * decision-layer parameters come from OOF predictions (nested: tuned on 4 folds, applied to the 5th).
"""
import json, os, time, hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from features import SEED, K, LABELS, SWAP_PERM, swap_features, swap_labels

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)
N_FOLDS = 5


def make_folds(y, groups, n=N_FOLDS, seed=SEED):
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


# --------------------------------------------------------------------------- metrics
def macro_f1(y, pred):
    f = []
    for c in range(K):
        tp = np.sum((y == c) & (pred == c)); fp = np.sum((y != c) & (pred == c)); fn = np.sum((y == c) & (pred != c))
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f))


def apply_weights(P, w):
    return (np.asarray(P) * np.asarray(w)).argmax(1)


WEIGHT_GRID = np.exp(np.linspace(np.log(0.2), np.log(10.0), 40))


def tune_class_weights(P, y, grid=WEIGHT_GRID, max_rounds=20, scorer=None, init=None):
    """Same coordinate search as notebook cell 105. scorer(y, pred) defaults to macro_f1 (added 2026-12-02 for E11)."""
    macro_f1_ = macro_f1 if scorer is None else scorer
    w = np.ones(K) if init is None else np.asarray(init, float).copy(); score = macro_f1_(y, apply_weights(P, w))
    for _ in range(max_rounds):
        improved = False
        for c in range(1, K):
            best_w, best_s = w[c], score
            for g in grid:
                t = w.copy(); t[c] = g; s = macro_f1_(y, apply_weights(P, t))
                if s > best_s + 1e-12:
                    best_w, best_s = g, s
            if best_s > score + 1e-12:
                w[c], score, improved = best_w, best_s, True
        if not improved:
            break
    return w


def panel(y, P, pred=None):
    """Full metric panel (dict). pred=None -> argmax."""
    y = np.asarray(y); P = np.clip(np.asarray(P, float), 1e-12, 1); P = P / P.sum(1, keepdims=True)
    pred = P.argmax(1) if pred is None else np.asarray(pred)
    out = {"log_loss": log_loss(y, P, labels=range(K)),
           "brier": float(np.mean(((np.eye(K)[y] - P) ** 2).sum(1))),
           "macro_auc": float(roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(K)))),
           "accuracy": float(np.mean(pred == y)), "macro_f1": macro_f1(y, pred)}
    aps = []
    for c, name in enumerate(LABELS):
        yc = (y == c); pi = yc.mean()
        ap = average_precision_score(yc, P[:, c]); aps.append(ap)
        tp = np.sum(yc & (pred == c)); npred = np.sum(pred == c)
        prec = tp / npred if npred else 0.0; rec = tp / yc.sum()
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.update({f"auc_{name}": float(roc_auc_score(yc, P[:, c])), f"ap_{name}": float(ap),
                    f"ap_lift_{name}": float(ap / pi), f"prec_{name}": float(prec), f"rec_{name}": float(rec),
                    f"f1_{name}": float(f1), f"f1_minus_trivial_{name}": float(f1 - 2 * pi / (1 + pi)),
                    f"pred_share_{name}": float(np.mean(pred == c))})
    out["macro_ap"] = float(np.mean(aps))
    return out


def precision_at_top(y, p, c, fracs=(0.01, 0.02, 0.05, 0.10, 0.25)):
    order = np.argsort(-p); yc = (np.asarray(y) == c)[order]; pi = yc.mean()
    rows = []
    for f in fracs:
        k = max(1, int(round(f * len(p))))
        rows.append({"class": LABELS[c], "top_frac": f, "n": k, "precision": yc[:k].mean(),
                     "lift": yc[:k].mean() / pi, "recall": yc[:k].sum() / yc.sum()})
    return rows


def recall_at_precision(y, p, c, target_prec):
    order = np.argsort(-p); yc = (np.asarray(y) == c)[order]
    tp = np.cumsum(yc); prec = tp / np.arange(1, len(yc) + 1)
    ok = np.flatnonzero(prec >= target_prec)
    ok = ok[ok >= 49]   # require >= 50 flagged rows to avoid tiny-n artefacts
    return (float(tp[ok[-1]] / yc.sum()), int(ok[-1] + 1)) if len(ok) else (0.0, 0)


# --------------------------------------------------------------------------- bootstrap
class GroupBootstrap:
    """Paired bootstrap over prompt groups; draws are fixed so every comparison uses the same resamples."""

    def __init__(self, groups, B=500, seed=SEED):
        codes, uniq = pd.factorize(np.asarray(groups))
        self.order = np.argsort(codes, kind="stable")
        self.bounds = np.r_[0, np.cumsum(np.bincount(codes))]
        rng = np.random.default_rng(seed)
        self.picks = [rng.integers(0, len(uniq), len(uniq)) for _ in range(B)]

    def idx(self, b):
        p = self.picks[b]
        starts, ends = self.bounds[p], self.bounds[p + 1]
        lens = ends - starts
        base = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens)
        return self.order[np.arange(lens.sum()) + base]

    def diff(self, metric, y, A, B_):
        """metric(y, A) - metric(y, B_) with 95% interval; A, B_ are whatever metric consumes."""
        d = []
        for b in range(len(self.picks)):
            i = self.idx(b)
            try:
                d.append(metric(y[i], A[i]) - metric(y[i], B_[i]))
            except ValueError:
                continue
        d = np.asarray(d)
        return {"point": float(metric(y, A) - metric(y, B_)), "lo": float(np.percentile(d, 2.5)),
                "hi": float(np.percentile(d, 97.5)), "B": len(d)}

    def ci(self, metric, y, A):
        v = []
        for b in range(len(self.picks)):
            i = self.idx(b)
            try:
                v.append(metric(y[i], A[i]))
            except ValueError:
                continue
        return {"point": float(metric(y, A)), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}


# common metric callables for bootstrap (fast numpy versions; equal to sklearn up to tie handling in AP)
def m_logloss(y, P):
    P = np.clip(P, 1e-12, 1); P = P / P.sum(1, keepdims=True)
    return float(-np.mean(np.log(P[np.arange(len(y)), y])))


def _auc(pos, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = pos.sum(); n0 = len(pos) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _ap(pos, s):
    o = np.argsort(-s, kind="stable"); t = pos[o]; tp = np.cumsum(t)
    return float(np.sum((tp / np.arange(1, len(t) + 1))[t]) / t.sum())


def m_ap(c): return lambda y, P: _ap(y == c, P[:, c])
def m_auc(c): return lambda y, P: _auc(y == c, P[:, c])
def m_macro_auc(y, P): return float(np.mean([_auc(y == c, P[:, c]) for c in range(K)]))
def m_macro_f1_pred(y, pred): return macro_f1(y, pred)


# --------------------------------------------------------------------------- OOF engine
def tta_proba(model, X, anti_cols):
    P = model.predict_proba(X)
    Ps = model.predict_proba(swap_features(X, anti_cols))
    return (P + Ps[:, SWAP_PERM]) / 2


def run_oof(name, make_model, X, y, folds, anti_cols, augment=False, fit_fn=None, cache=True, log=print):
    """OOF probabilities with TTA. make_model(fold_idx) -> estimator. Cached to results/oof_<name>.npz."""
    path = os.path.join(RESULTS, f"oof_{name}.npz")
    if cache and os.path.exists(path):
        z = np.load(path); log(f"[cache] {name}"); return z["P"], json.loads(str(z["meta"]))
    P = np.zeros((len(y), K)); meta = {"fit_s": [], "n_iter": []}
    for f, (tr, te) in enumerate(folds):
        t0 = time.time()
        Xtr, ytr = X.iloc[tr], y[tr]
        if augment:
            Xtr = pd.concat([Xtr, swap_features(Xtr, anti_cols)], axis=0); ytr = np.concatenate([ytr, swap_labels(ytr)])
        m = make_model(f)
        if fit_fn is None:
            m.fit(Xtr, ytr)
        else:
            m = fit_fn(m, Xtr, ytr, tr)
        P[te] = tta_proba(m, X.iloc[te], anti_cols)
        meta["fit_s"].append(round(time.time() - t0, 1))
        meta["n_iter"].append(int(getattr(m, "best_iteration_", 0) or getattr(m, "n_estimators", 0) or 0))
        log(f"  {name} fold {f}: {meta['fit_s'][-1]}s")
    np.savez_compressed(path, P=P, meta=json.dumps(meta))
    return P, meta


def nested_decision(P, y, folds, tuner=tune_class_weights):
    """Decision weights tuned on 4 OOF folds, applied to the 5th (no row is scored by weights it helped fit)."""
    pred = np.empty(len(y), int); W = []
    for tr, te in folds:
        w = tuner(P[tr], y[tr]); pred[te] = apply_weights(P[te], w); W.append(w)
    return pred, np.mean(W, 0)


def save_json(obj, name):
    with open(os.path.join(RESULTS, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
