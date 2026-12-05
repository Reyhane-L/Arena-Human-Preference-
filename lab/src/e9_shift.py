"""E9: competition-file parity and feature-distribution shift (no labels, no leaderboard, no prior estimation).

usage: python e9_shift.py DATA.parquet test_features.csv
"""
import sys, os, json
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import ks_2samp
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED
from harness import save_json

D = Data(sys.argv[1]); comp = pd.read_csv(sys.argv[2])
out = {"comp_rows": int(len(comp)), "row_id_unique": bool(comp["row_id"].is_unique)}
need = set(D.df.columns) - {"winner", "split", "prompt_group"}
out["missing_in_comp"] = sorted(need - set(comp.columns))
out["extra_in_comp"] = sorted(set(comp.columns) - need - {"row_id"})
Xc = D.featurize(comp, D.columns)
out["finite"] = bool(np.isfinite(Xc.to_numpy()).all())
out["comp_lang_coverage_top10"] = float(comp["prompt_primary_language"].isin(D.TOP_LANGUAGES).mean())
out["train_lang_coverage_top10"] = float(D.df.loc[D.is_train, "prompt_primary_language"].isin(D.TOP_LANGUAGES).mean())

Xtr, _, _ = D.train()
Z = pd.concat([Xtr, Xc], ignore_index=True); t = np.r_[np.zeros(len(Xtr)), np.ones(len(Xc))]
oof = np.zeros(len(t)); gains = np.zeros(Z.shape[1])
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Z, t):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=2, verbose=-1,
                           importance_type="gain").fit(Z.iloc[tr], t[tr])
    oof[te] = m.predict_proba(Z.iloc[te])[:, 1]; gains += m.feature_importances_
out["adversarial_auc"] = float(roc_auc_score(t, oof))
top = np.argsort(-gains)[:15]
rows = []
for j in top:
    c = Z.columns[j]
    a, b = Xtr[c].to_numpy(), Xc[c].to_numpy()
    rows.append({"feature": c, "gain_share": float(gains[j] / gains.sum()), "ks": float(ks_2samp(a, b).statistic),
                 "smd": float((b.mean() - a.mean()) / (np.sqrt((a.var() + b.var()) / 2) + 1e-9))})
out["top_shift_features"] = rows
save_json(out, "e9_shift.json")
print(json.dumps(out, indent=1))
