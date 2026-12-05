"""E16: high-confidence triage for tie / both_bad, on existing 5-seed train+val OOF (v2 and v1). No training, no test split.
Pre-declared: score = the class probability itself; k in {0.5,1,2,5,10}% of rows; group bootstrap B=1000 over prompts."""
import sys, os, glob, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, LABELS
from harness import make_folds, GroupBootstrap
D = Data("data/slim.parquet"); X, y, g, isval = D.trainval()
P2 = np.mean([np.load(f)["P"] for f in sorted(glob.glob("results/oof_e12_v2_tv_seed*.npz"))], 0)
P1 = np.load("results/oof_stage1_tv_ensemble.npz")["P"]
folds = make_folds(y, g); fold_of = np.zeros(len(y), int)
for f, (_, te) in enumerate(folds): fold_of[te] = f
bs = GroupBootstrap(g, B=1000)
KS = [0.005, 0.01, 0.02, 0.05, 0.10]
def prec_at(yy, s, k, target):
    n = max(1, int(round(k * len(s)))); top = np.argsort(-s, kind="stable")[:n]
    return float(np.isin(yy[top], target).mean())
out = {"rows": [], "profile": {}, "decisive_flips": {}}
for name, target, score in [("tie", [2], lambda P: P[:, 2]), ("both_bad", [3], lambda P: P[:, 3]),
                            ("no_winner", [2, 3], lambda P: P[:, 2] + P[:, 3])]:
    base = float(np.isin(y, target).mean())
    for k in KS:
        f2 = lambda yy, PP: prec_at(yy, score(PP), k, target)
        ci = bs.ci(f2, y, P2); d = bs.diff(f2, y, P2, P1)
        per_fold = [prec_at(y[fold_of == f], score(P2[fold_of == f]), k, target) for f in range(5)]
        n = int(round(k * len(y))); top = np.argsort(-score(P2), kind="stable")[:n]
        out["rows"].append({"class": name, "top_k": k, "n_rows": n, "base_rate": round(base, 4),
                            "precision_v2": round(ci["point"], 4), "ci": [round(ci["lo"], 4), round(ci["hi"], 4)],
                            "lift": round(ci["point"] / base, 2), "per_fold_min_max": [round(min(per_fold), 3), round(max(per_fold), 3)],
                            "mean_predicted_prob": round(float(score(P2)[top].mean()), 4),
                            "v2_minus_v1": round(d["point"], 4), "v2_minus_v1_ci": [round(d["lo"], 4), round(d["hi"], 4)]})
# what the top-1% sets look like (descriptive)
raw = D.df[D.is_train | D.is_val].reset_index(drop=True)
nz = (X[D.ANTI_COLS].abs() > 1e-9).sum(1).to_numpy()
desc = pd.DataFrame({"any_refusal": ((raw.a_has_refusal > 0) | (raw.b_has_refusal > 0)).to_numpy(),
                     "both_refuse": ((raw.a_has_refusal > 0) & (raw.b_has_refusal > 0)).to_numpy(),
                     "shorter_response_tokens": np.minimum(raw.a_token_count, raw.b_token_count).to_numpy(),
                     "identical_features": nz == 0, "n_nonzero_AB_diffs": nz,
                     "prompt_tokens": raw.prompt_token_count.to_numpy(),
                     "prompt_repeated": pd.Series(g).map(pd.Series(g).value_counts()).to_numpy() > 1})
for name, s in [("tie", P2[:, 2]), ("both_bad", P2[:, 3])]:
    top = np.argsort(-s)[: int(round(0.01 * len(y)))]
    out["profile"][name] = {"top1pct": desc.iloc[top].agg(["mean", "median"]).loc[["mean"]].round(3).to_dict("records")[0],
                            "all_rows": desc.agg(["mean"]).round(3).to_dict("records")[0],
                            "top1pct_label_mix": pd.Series(y[top]).map(dict(enumerate(LABELS))).value_counts(normalize=True).round(3).to_dict()}
# 'suspicious' labels: most confident decisive predictions that the vote contradicts
dec = np.maximum(P2[:, 0], P2[:, 1]); side = np.where(P2[:, 0] >= P2[:, 1], 0, 1)
for k in [0.01, 0.05]:
    top = np.argsort(-dec)[: int(round(k * len(y)))]
    lab = y[top]
    out["decisive_flips"][f"top{k:.0%}"] = {"mean_confidence": round(float(dec[top].mean()), 3),
        "agree": round(float((lab == side[top]).mean()), 3), "opposite_side": round(float((lab == 1 - side[top]).mean()), 3),
        "tie": round(float((lab == 2).mean()), 3), "both_bad": round(float((lab == 3).mean()), 3)}
json.dump(out, open("results/e16_triage.json", "w"), indent=1)
print(pd.DataFrame(out["rows"]).to_string()); print(json.dumps(out["profile"], indent=1)); print(out["decisive_flips"])
