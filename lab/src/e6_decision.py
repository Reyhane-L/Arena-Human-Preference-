"""E6: decision layer on the frozen ranker's OOF probabilities (all nested: tuned on 4 folds, scored on the 5th).

Rules compared
  argmax         : no weights
  prior_div      : divide by train prior (no tuning)
  diag           : diagonal class weights, coordinate search (notebook cell 105 method)
  linear         : general 4x4 linear decision map argmax(P @ W), coordinate search started from diag
  share_match    : diagonal weights chosen so predicted shares match the training-fold class shares
Also: optimism of non-nested tuning, and robustness of fixed weights to a +/-20% shift in minority priors
(simulated by class re-weighting of OOF rows; NO estimate of competition priors is made).
"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, K, LABELS
from harness import make_folds, macro_f1, apply_weights, tune_class_weights, panel, GroupBootstrap, save_json, RESULTS

GRID = np.exp(np.linspace(np.log(0.2), np.log(10.0), 40))


def wf1(y, pred, sw=None):
    """macro-F1 with optional sample weights."""
    sw = np.ones(len(y)) if sw is None else sw; f = []
    for c in range(K):
        tp = sw[(y == c) & (pred == c)].sum(); fp = sw[(y != c) & (pred == c)].sum(); fn = sw[(y == c) & (pred != c)].sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f))


def tune_linear(P, y, rounds=4):
    w = tune_class_weights(P, y); W = np.diag(w); best = macro_f1(y, (P @ W).argmax(1))
    steps = np.r_[-np.geomspace(0.01, 2, 15)[::-1], 0, np.geomspace(0.01, 2, 15)]
    for _ in range(rounds):
        improved = False
        for i in range(K):
            for j in range(K):
                if i == j and j == 0:
                    continue
                base = W[i, j]
                for s in steps:
                    W[i, j] = base + s; sc = macro_f1(y, (P @ W).argmax(1))
                    if sc > best + 1e-9:
                        best, base, improved = sc, base + s, True
                W[i, j] = base
        if not improved:
            break
    return W


def tune_share_match(P, y):
    target = np.bincount(y, minlength=K) / len(y); w = np.ones(K)
    for _ in range(200):
        share = np.bincount(apply_weights(P, w), minlength=K) / len(y)
        w[1:] *= np.exp(0.5 * (np.log(target[1:] + 1e-9) - np.log(share[1:] + 1e-9)))
    return w


def nested(P, y, folds, rule):
    pred = np.empty(len(y), int); params = []
    for tr, te in folds:
        if rule == "argmax":
            pred[te] = P[te].argmax(1); params.append(np.ones(K))
        elif rule == "prior_div":
            w = 1 / (np.bincount(y[tr], minlength=K) / len(tr)); pred[te] = apply_weights(P[te], w); params.append(w / w[0])
        elif rule == "diag":
            w = tune_class_weights(P[tr], y[tr]); pred[te] = apply_weights(P[te], w); params.append(w)
        elif rule == "share_match":
            w = tune_share_match(P[tr], y[tr]); pred[te] = apply_weights(P[te], w); params.append(w)
        elif rule == "linear":
            W = tune_linear(P[tr], y[tr]); pred[te] = (P[te] @ W).argmax(1); params.append(W)
    return pred, params


if __name__ == "__main__":
    D = Data(sys.argv[1]); X, y, g = D.train(); folds = make_folds(y, g)
    P = np.load(os.path.join(RESULTS, "oof_FINAL_ranker.npz"))["P"]
    bs = GroupBootstrap(g, B=300)
    out = {"rules": {}, "paired_vs_diag": {}}
    preds = {}
    for rule in ["argmax", "prior_div", "share_match", "diag", "linear"]:
        pred, params = nested(P, y, folds, rule); preds[rule] = pred
        pn = panel(y, P, pred)
        out["rules"][rule] = {"macro_f1": pn["macro_f1"], "ci": bs.ci(macro_f1, y, pred),
                              **{k: pn[k] for k in pn if k.startswith(("prec_", "rec_", "f1_", "pred_share_"))},
                              "accuracy": pn["accuracy"],
                              "params_mean": np.mean(params, 0).round(3).tolist()}
        print(rule, round(pn["macro_f1"], 4), "tie F1", round(pn["f1_tie"], 4), "bb F1", round(pn["f1_both_bad"], 4))
    for rule in preds:
        if rule != "diag":
            out["paired_vs_diag"][rule] = bs.diff(macro_f1, y, preds[rule], preds["diag"])
    # optimism: tune on all OOF rows, score on the same rows
    w_all = tune_class_weights(P, y); out["optimism_diag"] = {"non_nested": macro_f1(y, apply_weights(P, w_all)),
                                                             "nested": out["rules"]["diag"]["macro_f1"], "weights_all": w_all.tolist()}
    # prior-shift robustness of fixed (all-OOF-tuned) diagonal weights
    rob = []
    for f_t in (0.8, 1.0, 1.2):
        for f_b in (0.8, 1.0, 1.2):
            mult = np.array([1, 1, f_t, f_b]); sw = mult[y]
            # renormalise so decisive classes absorb the change
            fixed = wf1(y, apply_weights(P, w_all), sw)
            rob.append({"tie_prior_x": f_t, "bb_prior_x": f_b, "f1_fixed_weights": round(fixed, 4)})
    out["prior_shift_robustness"] = rob
    cm = pd.crosstab(pd.Series(y, name="true").map(dict(enumerate(LABELS))),
                     pd.Series(preds["diag"], name="pred").map(dict(enumerate(LABELS))))[LABELS].reindex(LABELS)
    out["confusion_diag"] = cm.to_dict()
    save_json(out, "e6_report.json")
    print(json.dumps({k: out[k] for k in ("paired_vs_diag", "optimism_diag", "prior_shift_robustness")}, indent=1, default=float))
    print(cm)
