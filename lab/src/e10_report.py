"""E10 report: paired comparisons of every arm vs base (seed-averaged OOF, TRAIN rows only) + adversarial AUC per feature set.
Adoption bar (pre-registered in MODEL_RESEARCH_AND_SELECTION.md, unchanged): CI excludes 0 AND
(Δ log loss <= -0.002 OR Δ minority AP >= +0.005 OR Δ nested macro-F1 >= +0.005)."""
import sys, os, json, glob
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, K, LABELS
from harness import make_folds, nested_decision, macro_f1, GroupBootstrap, _ap, _auc, m_logloss, RESULTS
from e10_cluster import arms, fingerprint, cluster_features
from e3_pair_features import SHIFTED

D = Data("data/slim.parquet"); X, y, g = D.train(); X = X.drop(columns=SHIFTED)
folds = make_folds(y, g); bs = GroupBootstrap(g, B=500)
A = arms(D, X)


def load(arm, key="P"):
    fs = sorted(glob.glob(os.path.join(RESULTS, f"oof_e10_{arm}_seed*.npz")))
    return (np.mean([np.load(f)[key] for f in fs], 0), len(fs)) if fs else (None, 0)


def nowin_auc(P): return _auc(y >= 2, P[:, 2] + P[:, 3])


metrics = {"log_loss": lambda yy, PP: m_logloss(yy, PP), "tie_AP": lambda yy, PP: _ap(yy == 2, PP[:, 2]),
           "both_bad_AP": lambda yy, PP: _ap(yy == 3, PP[:, 3]), "nowinner_AUC": lambda yy, PP: _auc(yy >= 2, PP[:, 2] + PP[:, 3])}
Pb, nb = load("base"); pred_b, _ = nested_decision(Pb, y, folds)
out = {"n_rows": int(len(y)), "base": {"seeds": nb, **{k: f(y, Pb) for k, f in metrics.items()}, "nested_f1": macro_f1(y, pred_b)}}
for arm in A:
    if arm == "base": continue
    P, n = load(arm)
    if P is None: continue
    pred, _ = nested_decision(P, y, folds)
    r = {"seeds": n, **{k: f(y, P) for k, f in metrics.items()}, "nested_f1": macro_f1(y, pred)}
    r["delta"] = {k: bs.diff(lambda yy, PP, f=f: f(yy, PP), y, P, Pb) for k, f in metrics.items()}
    r["delta"]["nested_f1"] = bs.diff(macro_f1, y, pred, pred_b)
    d = r["delta"]
    ci_ok = lambda m, sgn: (d[m]["hi"] < 0) if sgn < 0 else (d[m]["lo"] > 0)
    r["passes_bar"] = bool((ci_ok("log_loss", -1) and d["log_loss"]["point"] <= -0.002) or
                           (ci_ok("tie_AP", 1) and d["tie_AP"]["point"] >= 0.005) or
                           (ci_ok("both_bad_AP", 1) and d["both_bad_AP"]["point"] >= 0.005) or
                           (ci_ok("nested_f1", 1) and d["nested_f1"]["point"] >= 0.005))
    if A[arm][1]:                                            # file-size robustness: rows of folds 0-3 (in 26k files)
        P2, _ = load(arm, "P_alt"); idx = np.concatenate([folds[i][1] for i in range(4)])
        r["file_size_check_folds0to3"] = {k: {"13k_file": f(y[idx], P[idx]), "26k_file": f(y[idx], P2[idx])} for k, f in metrics.items()}
    out[arm] = r

# adversarial AUC: train rows vs competition rows, per feature set (cluster features computed within each file)
comp = pd.read_csv("data/test_features.csv")
Xc = D.featurize(comp.drop(columns=["row_id"]), D.columns).drop(columns=SHIFTED)
raw_tr = D.df[D.is_train].reset_index(drop=True)
Ftr = pd.concat([cluster_features(fingerprint(raw_tr.iloc[te]), X.iloc[te], "full") for _, te in folds]).loc[X.index]
Fc = cluster_features(fingerprint(comp), Xc, "full")


def adv(cols_tr, cols_c):
    Z = pd.concat([cols_tr, cols_c], ignore_index=True); t = np.r_[np.zeros(len(cols_tr)), np.ones(len(cols_c))]
    s = np.zeros(len(t))
    for a, b in StratifiedKFold(3, shuffle=True, random_state=42).split(Z, t):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, verbose=-1, n_jobs=2).fit(Z.iloc[a], t[a])
        s[b] = m.predict_proba(Z.iloc[b])[:, 1]
    return float(roc_auc_score(t, s))


out["adversarial_auc"] = {}
for arm, (drop, mode) in A.items():
    a_tr, a_c = X.drop(columns=drop), Xc.drop(columns=drop)
    if mode == "count": a_tr, a_c = pd.concat([a_tr, Ftr[["clu_n_other"]]], axis=1), pd.concat([a_c, Fc[["clu_n_other"]]], axis=1)
    if mode == "full": a_tr, a_c = pd.concat([a_tr, Ftr], axis=1), pd.concat([a_c, Fc], axis=1)
    out["adversarial_auc"][arm] = adv(a_tr, a_c)
out["cluster_feature_shift"] = {"share_with_repeat_train_fold_files": float((Ftr.clu_n_other > 0).mean()),
                                "share_with_repeat_competition_file": float((Fc.clu_n_other > 0).mean())}
json.dump(out, open(os.path.join(RESULTS, "e10_report.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
