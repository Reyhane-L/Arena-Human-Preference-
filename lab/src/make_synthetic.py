"""Synthetic stand-in with the slim parquet's schema, ONLY for smoke-testing the code (not for results)."""
import sys
import numpy as np, pandas as pd

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
rng = np.random.default_rng(0)
d = {}
for s in ["word_count", "token_count", "has_refusal", "list_item_count", "repetition_density"]:
    d[f"a_{s}"] = rng.poisson(50, n); d[f"b_{s}"] = rng.poisson(50, n)
for s in ["bold", "list_unordered", "tokens"]:
    d[f"dataset_a_{s}"] = rng.poisson(5, n); d[f"dataset_b_{s}"] = rng.poisson(5, n)
for s in ["word_count", "requests_code", "requests_detailed"]:
    d[f"prompt_{s}"] = rng.poisson(3, n)
for s in ["complexity", "math"]:
    d[f"cat_{s}"] = rng.integers(0, 2, n)
for s in ["bold_total", "total_headers", "user_tokens"]:
    d[s] = rng.poisson(4, n)
langs = np.array(["en", "ru", "zh", "fa", "de", "es", "fr", "ja", "ko", "pt", "it", "ar"])
d["prompt_primary_language"] = rng.choice(langs, n); d["a_primary_language"] = rng.choice(langs, n)
d["b_primary_language"] = rng.choice(langs, n)
scripts = np.array(["latin", "cyrillic", "cjk", "arabic", "other"])
d["prompt_script"] = rng.choice(scripts, n); d["a_script"] = rng.choice(scripts, n); d["b_script"] = rng.choice(scripts, n)
logit_a = 0.02 * (d["a_word_count"] - d["b_word_count"])
p = np.column_stack([np.exp(logit_a), np.exp(-logit_a), np.full(n, 0.45), np.full(n, 0.35)])
p /= p.sum(1, keepdims=True)
d["winner"] = np.array(["model_a", "model_b", "tie", "both_bad"])[[rng.choice(4, p=r) for r in p]]
d["prompt_group"] = [f"g{x}" for x in rng.integers(0, int(n * 0.93), n)]
pd.DataFrame(d).to_parquet("synthetic_slim.parquet", index=False)
print("synthetic_slim.parquet", n)
