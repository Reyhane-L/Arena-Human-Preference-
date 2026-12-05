"""E14 report: paired comparisons (seed-averaged TRAIN OOF) of SL arms vs A1_count baseline and SL_group vs SL_prior."""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data
from harness import make_folds, nested_decision, macro_f1, GroupBootstrap, _ap, _auc, m_logloss, save_json
D = Data("data/slim.parquet"); X, y, g = D.train(); folds = make_folds(y, g); bs = GroupBootstrap(g, B=1000)
L = lambda a: np.mean([np.load(f)["P"] for f in sorted(glob.glob(f"results/oof_{a}_seed[01].npz"))], 0)
M = {"log_loss": m_logloss, "tie_AP": lambda yy, P: _ap(yy == 2, P[:, 2]), "both_bad_AP": lambda yy, P: _ap(yy == 3, P[:, 3]),
     "nowinner_AUC": lambda yy, P: _auc(yy >= 2, P[:, 2] + P[:, 3])}
P = {a: L(f) for a, f in [("base", "e10_A1_count"), ("SL_group", "e14_SL_group"), ("SL_prior", "e14_SL_prior")]}
pred = {a: nested_decision(p, y, folds)[0] for a, p in P.items()}
out = {a: {**{k: f(y, p) for k, f in M.items()}, "nested_f1": macro_f1(y, pred[a])} for a, p in P.items()}
def cmp(a, b):
    d = {k: bs.diff(f, y, P[a], P[b]) for k, f in M.items()}; d["nested_f1"] = bs.diff(macro_f1, y, pred[a], pred[b]); return d
out["SL_group_vs_base"], out["SL_prior_vs_base"], out["SL_group_vs_SL_prior"] = cmp("SL_group", "base"), cmp("SL_prior", "base"), cmp("SL_group", "SL_prior")
for arm in ("SL_group", "SL_prior"):
    d = out[f"{arm}_vs_base"]; ok = lambda m, s: (d[m]["hi"] < 0) if s < 0 else (d[m]["lo"] > 0)
    out[f"{arm}_passes_bar"] = bool((ok("log_loss", -1) and d["log_loss"]["point"] <= -0.002) or
        any(ok(m, 1) and d[m]["point"] >= 0.005 for m in ("tie_AP", "both_bad_AP", "nested_f1")))
save_json(out, "e14_report.json")
for k in ("base", "SL_group", "SL_prior"): print(k, {m: round(v, 4) for m, v in out[k].items()})
for k in ("SL_group_vs_base", "SL_prior_vs_base", "SL_group_vs_SL_prior"):
    print(k, {m: f"{v['point']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}]" for m, v in out[k].items()})
print("passes bar:", out["SL_group_passes_bar"], out["SL_prior_passes_bar"])
