"""E9b: which feature blocks carry the train-vs-competition shift? Adversarial AUC after dropping blocks."""
import sys, os, json
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, GLOBAL_COLS
from harness import save_json
D = Data(sys.argv[1]); comp = pd.read_csv(sys.argv[2]); Xc = D.featurize(comp, D.columns); Xtr, _, _ = D.train()
tr = D.df[D.is_train]
out = {"ratio_ds_tokens_over_token_count": {}}
for n, f in [("train", tr), ("comp", comp)]:
    r = (f["dataset_a_tokens"] + 1) / (f["a_token_count"] + 1)
    out["ratio_ds_tokens_over_token_count"][n] = np.percentile(r, [10, 50, 90]).round(3).tolist()
def adv(cols):
    Z = pd.concat([Xtr[cols], Xc[cols]], ignore_index=True); t = np.r_[np.zeros(len(Xtr)), np.ones(len(Xc))]
    oof = np.zeros(len(t))
    for a, b in StratifiedKFold(3, shuffle=True, random_state=SEED).split(Z, t):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, n_jobs=2, verbose=-1).fit(Z.iloc[a], t[a])
        oof[b] = m.predict_proba(Z.iloc[b])[:, 1]
    return float(roc_auc_score(t, oof))
glob = [c for c in D.columns if c in GLOBAL_COLS]
ds = [c for c in D.columns if "_ds_" in c]
prompt = [c for c in D.CTX_COLS if c.startswith("prompt_")]
cat = [c for c in D.CTX_COLS if c.startswith("cat_")]
resp = [c for c in D.ANTI_COLS + D.SYM_COLS if c not in ds]
sets = {"all": D.columns, "drop_global": [c for c in D.columns if c not in glob],
        "drop_global_ds": [c for c in D.columns if c not in glob + ds],
        "drop_global_ds_cat": [c for c in D.columns if c not in glob + ds + cat],
        "only_anti(d_*)": D.ANTI_COLS, "only_response_pairs_no_ds": resp, "only_prompt": prompt, "only_cat": cat,
        "only_global": glob, "only_ds": ds}
out["adversarial_auc"] = {k: round(adv(v), 4) for k, v in sets.items()}
save_json(out, "e9b_shift_ablate.json"); print(json.dumps(out, indent=1))
