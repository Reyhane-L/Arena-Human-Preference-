"""E15: label-free test of the 'competition rows are later turns of conversations' hypothesis.
Uses features only (train+val rows; competition file). No labels, no test split."""
import sys, os, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data
D = Data("data/slim.parquet"); tv = D.df[D.is_train | D.is_val].reset_index(drop=True)
comp = pd.read_csv("data/test_features.csv")
P2 = np.load("results/final_model_v2/competition_proba_v2.npz")["P"]
out = {}
def lr(a, b): return np.log(a.clip(lower=1) / b.clip(lower=1))
for nm, d in [("train_val", tv), ("competition", comp)]:
    ru, ra, rb = lr(d.user_tokens, d.prompt_token_count), lr(d.dataset_a_tokens, d.a_token_count), lr(d.dataset_b_tokens, d.b_token_count)
    o = {"n": len(d),
         "user_ratio_q10_50_90": np.exp(ru.quantile([.1, .5, .9])).round(2).tolist(),
         "asst_a_ratio_q10_50_90": np.exp(ra.quantile([.1, .5, .9])).round(2).tolist(),
         "spearman_user_vs_asstA": round(spearmanr(ru, ra)[0], 3),
         "spearman_asstA_vs_asstB": round(spearmanr(ra, rb)[0], 3),
         "median_prompt_tokens": float(d.prompt_token_count.median()),
         "median_a_tokens": float(d.a_token_count.median()), "median_ds_a_tokens": float(d.dataset_a_tokens.median())}
    out[nm] = o
    out[nm]["_ru"], out[nm]["_ra"], out[nm]["_rb"] = ru, ra, rb
t, c = out["train_val"], out["competition"]
thr_u = t["_ru"].quantile(0.99); thr_a = t["_ra"].quantile(0.99)
c["share_user_ratio_above_train_p99"] = round(float((c["_ru"] > thr_u).mean()), 3)
c["share_asstA_ratio_above_train_p99"] = round(float((c["_ra"] > thr_a).mean()), 3)
c["share_both_asst_above_train_p99"] = round(float(((c["_ra"] > thr_a) & (c["_rb"] > out["train_val"]["_rb"].quantile(.99))).mean()), 3)
# within competition: does inflation on the user side go with inflation on both assistant sides?
b = pd.cut(np.exp(c["_ru"]), [0, 1.5, 3, 6, 12, 1e9], labels=["<1.5", "1.5-3", "3-6", "6-12", ">12"])
tab = pd.DataFrame({"bucket": b, "ra": np.exp(c["_ra"]), "rb": np.exp(c["_rb"]), "ptie": P2[:, 2], "pbb": P2[:, 3],
                    "prompt_tok": comp.prompt_token_count})
c["by_user_ratio_bucket"] = tab.groupby("bucket", observed=True).agg(n=("ra", "size"), median_asstA_ratio=("ra", "median"),
    median_asstB_ratio=("rb", "median"), median_prompt_tokens=("prompt_tok", "median"),
    v2_mean_p_tie=("ptie", "mean"), v2_mean_p_bothbad=("pbb", "mean")).round(3).reset_index().astype(str).to_dict("records")
cats = [x for x in comp.columns if x.startswith("cat_") and comp[x].nunique() <= 2]
c["cat_flag_mean_shift_top5"] = (comp[cats].mean() - tv[cats].mean()).abs().sort_values(ascending=False).head(5).round(3).to_dict()
for d in (t, c):
    for k in ("_ru", "_ra", "_rb"): d.pop(k)
json.dump(out, open("results/e15_multiturn.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
