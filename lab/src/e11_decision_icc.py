"""E11 (approved 2026-12-02): cheap analyses on TRAIN-only OOF predictions (no training, no validation, no test).
  A2  decision weights conditional on the prompt-fingerprint repeat bucket (bucket computed within each fold "file")
  B3  minimax decision weights: maximise worst-case macro-F1 over a band of class priors (no estimate of any target prior)
  B1  prompt-level share of the residual variance for tie / both_bad (one-way random-effects ICC on OOF residuals)
All decision-layer numbers are nested (tuned on 4 folds, scored on the 5th).
usage: python e11_decision_icc.py OOF.npz [OOF2.npz ...]   (several files are averaged = seed ensemble)
"""
import sys, os, json, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, K, LABELS
from harness import make_folds, tune_class_weights, apply_weights, macro_f1, GroupBootstrap, RESULTS
from e10_cluster import fingerprint

D = Data("data/slim.parquet"); X, y, g = D.train()
raw = D.df[D.is_train].reset_index(drop=True); fp = fingerprint(raw)
folds = make_folds(y, g)
P = np.mean([np.load(p)["P"] for p in sys.argv[1:]], 0)
tag = "+".join(os.path.basename(p).replace(".npz", "") for p in sys.argv[1:])
bs = GroupBootstrap(g, B=300)
out = {"oof": tag}

# repeat count inside each fold-file (same definition as the A1 features)
cnt = np.zeros(len(y), int)
for _, te in folds:
    s = pd.Series(fp[te]); cnt[te] = s.map(s.value_counts()).to_numpy()
bucket = np.minimum(cnt, 3)                                        # 1, 2, >=3

# ---- baseline nested global weights
pred_g = np.zeros(len(y), int)
for k, (tr, te) in enumerate(folds):
    w = tune_class_weights(P[tr], y[tr]); pred_g[te] = apply_weights(P[te], w)
out["global_nested_f1"] = macro_f1(y, pred_g)

# ---- A2: per-bucket weights (fall back to global weights if a bucket has < 1500 tuning rows)
pred_b = np.zeros(len(y), int)
for tr, te in folds:
    wg = tune_class_weights(P[tr], y[tr])
    for b in np.unique(bucket):
        a, t = tr[bucket[tr] == b], te[bucket[te] == b]
        w = tune_class_weights(P[a], y[a]) if len(a) >= 1500 else wg
        pred_b[te[bucket[te] == b]] = apply_weights(P[t], w)
out["A2_bucket_nested_f1"] = macro_f1(y, pred_b)
out["A2_minus_global"] = bs.diff(macro_f1, y, pred_b, pred_g)
out["bucket_sizes"] = {int(b): int((bucket == b).sum()) for b in np.unique(bucket)}


# ---- B3: minimax weights over a prior band (row reweighting simulates other class mixes)
def wf1(y_, p_, sw):
    cm = np.bincount(y_ * K + p_, weights=sw, minlength=K * K).reshape(K, K)
    tp = np.diag(cm); f = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1e-12)
    return float(f.mean())


SCEN = [(a, b) for a in (0.7, 1.0, 1.3) for b in (0.7, 1.0, 1.3)]       # multipliers on tie and both_bad prevalence


def scen_w(y_, a, b):
    m = np.array([1.0, 1.0, a, b]); pi = np.bincount(y_, minlength=K) / len(y_)
    tgt = pi * m; tgt /= tgt.sum()
    return (tgt / pi)[y_]


pred_mm = np.zeros(len(y), int)
for tr, te in folds:
    W = [scen_w(y[tr], a, b) for a, b in SCEN]
    scorer = lambda yy, pp, W=W: min(wf1(yy, pp, w) for w in W)
    w0 = tune_class_weights(P[tr], y[tr])                          # start at the global solution (fair comparison)
    w = tune_class_weights(P[tr], y[tr], scorer=scorer, init=w0); pred_mm[te] = apply_weights(P[te], w)
rows = []
for a, b in SCEN:
    sw = scen_w(y, a, b)
    rows.append({"tie_x": a, "both_bad_x": b, "global_weights": round(wf1(y, pred_g, sw), 4), "minimax_weights": round(wf1(y, pred_mm, sw), 4)})
out["B3_scenarios"] = rows
out["B3_worst_case"] = {"global": min(r["global_weights"] for r in rows), "minimax": min(r["minimax_weights"] for r in rows)}
out["B3_nominal_minus_global"] = bs.diff(macro_f1, y, pred_mm, pred_g)

# ---- B1-lite: one-way random-effects ICC of OOF residuals by prompt group (descriptive; uses labels of TRAIN only)
icc = {}
for c in (2, 3):
    r = (y == c).astype(float) - P[:, c]
    df = pd.DataFrame({"g": g, "r": r}); st = df.groupby("g").r.agg(["mean", "count"])
    st = st[st["count"] >= 2]; d2 = df[df.g.isin(st.index)]
    n_g = st["count"].to_numpy(); k = len(st); N = n_g.sum()
    msb = (n_g * (st["mean"] - d2.r.mean()) ** 2).sum() / (k - 1)
    msw = ((d2.r - d2.g.map(st["mean"])) ** 2).sum() / (N - k)
    n0 = (N - (n_g ** 2).sum() / N) / (k - 1)
    icc[LABELS[c]] = {"icc": float((msb - msw) / (msb + (n0 - 1) * msw)), "groups": int(k), "rows": int(N)}
out["B1_residual_icc_by_prompt"] = icc
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(RESULTS, f"e11_{tag[:60]}.json"), "w"), indent=1)
