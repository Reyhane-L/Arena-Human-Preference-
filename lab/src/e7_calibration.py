"""E7: calibration of the frozen ranker (OOF): per-class ECE; nested temperature and vector scaling."""
import sys, os, json
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, K, LABELS
from harness import make_folds, GroupBootstrap, m_logloss, macro_f1, save_json, RESULTS
from e6_decision import nested

def ece(y, P, c, bins=15):
    p = P[:, c]; t = (y == c).astype(float); q = np.quantile(p, np.linspace(0, 1, bins + 1)); idx = np.clip(np.searchsorted(q, p, "right") - 1, 0, bins - 1)
    return float(sum(abs(t[idx == b].mean() - p[idx == b].mean()) * np.mean(idx == b) for b in range(bins) if np.any(idx == b)))
def scale(th, L, kind):
    Z = L * th[0] if kind == "temp" else L * th[:K] + np.r_[0, th[K:]]
    Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)
D = Data(sys.argv[1]); X, y, g = D.train(); folds = make_folds(y, g)
P = np.load(os.path.join(RESULTS, "oof_FINAL_ranker.npz"))["P"]; L = np.log(np.clip(P, 1e-12, 1))
out = {"raw": {"log_loss": m_logloss(y, P), **{f"ece_{l}": ece(y, P, c) for c, l in enumerate(LABELS)}}}
bs = GroupBootstrap(g, B=300)
for kind, x0 in (("temp", np.ones(1)), ("vector", np.r_[np.ones(K), np.zeros(K - 1)])):
    Pc = np.zeros_like(P)
    for tr, te in folds:
        th = minimize(lambda t: m_logloss(y[tr], scale(t, L[tr], kind)), x0, method="L-BFGS-B").x; Pc[te] = scale(th, L[te], kind)
    pf, _ = nested(Pc, y, folds, "diag"); p0, _ = nested(P, y, folds, "diag")
    out[kind] = {"log_loss": m_logloss(y, Pc), "d_logloss": bs.diff(m_logloss, y, Pc, P),
                 **{f"ece_{l}": ece(y, Pc, c) for c, l in enumerate(LABELS)}, "nested_f1_diff": bs.diff(macro_f1, y, pf, p0)}
save_json(out, "e7_report.json"); print(json.dumps(out, indent=1, default=float))
