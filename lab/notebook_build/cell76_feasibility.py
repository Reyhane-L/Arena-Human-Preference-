# ===== 7.6.3 Is there any voter / session structure to link? (label-free on the competition file; train + validation only for labels) =====
# Research check only. Nothing here feeds a model or a submission. Uses `comp` from cell 175 (features only, no labels) and the
# train + validation rows of `df`. The notebook test split is not used. Do NOT re-run cells 169 or 173.
import json
if "comp" not in globals():                                  # fresh-session fallback: load the features-only competition file
    comp = pd.read_csv(find_test_file()) if "find_test_file" in globals() else pd.read_csv(os.path.join(DATA_DIR, "test_features.csv"))
_tv = (is_train | is_val)
_d = df.loc[_tv].reset_index(drop=True)
_FP = sorted(c for c in comp.columns if c.startswith(("prompt_", "cat_")))          # the 54 raw prompt/category columns
_fp_tv = pd.util.hash_pandas_object(_d[_FP], index=False).to_numpy()
_fp_c = pd.util.hash_pandas_object(comp[_FP], index=False).to_numpy()
_pg = groups_all[_tv]; _w = _d["winner"].to_numpy()
_res = {}

# (a) how well does the 54-column fingerprint identify a prompt? (train + val, where the true prompt group is known)
_t = pd.DataFrame({"fp": _fp_tv, "pg": _pg})
_pairs = lambda keys: int((lambda s: (s * (s - 1) // 2).sum())(_t.groupby(keys).size()))
_res["fingerprint precision (same fp -> same prompt)"] = _pairs(["fp", "pg"]) / _pairs("fp")
_res["fingerprint recall (same prompt -> same fp)"] = _pairs(["fp", "pg"]) / _pairs("pg")
# (b) overlap between the files (a count of identical feature fingerprints; no labels are read or inferred)
_in = np.isin(_fp_c, _fp_tv)
_res["competition rows whose fingerprint occurs in train+val"] = float(_in.mean())
_res["... excluding prompts of 5 words or fewer"] = float(_in[(comp["prompt_word_count"] > 5).to_numpy()].mean())
# (c) does file order carry session structure?  observed vs random-order rate of identical neighbours
def _adj(keys):
    k = pd.Series(keys); p = k.value_counts(normalize=True).to_numpy()
    return float((k.values[1:] == k.values[:-1]).mean()), float((p ** 2).sum())
_res["adjacent same fingerprint, competition (observed, random-order)"] = _adj(_fp_c)
_res["adjacent same prompt, train+val (observed, random-order)"] = _adj(_pg)
_res["competition row_id is exactly 0..n-1"] = bool((comp["row_id"].to_numpy() == np.arange(len(comp))).all())
# (d) train + val labels only: does the previous row's vote predict this row's vote when the prompts differ?
_diff = _pg[1:] != _pg[:-1]
_pri = pd.Series(_w).value_counts(normalize=True).to_numpy()
_res["vote agreement of neighbours with different prompts (observed, chance)"] = (float((_w[1:] == _w[:-1])[_diff].mean()), float((_pri ** 2).sum()))
_sym = np.isin(_w, ["tie", "both_bad"])
_res["P(tie/both_bad | previous row tie/both_bad)"] = float(_sym[1:][_diff & _sym[:-1]].mean())
_res["P(tie/both_bad | previous row not)"] = float(_sym[1:][_diff & ~_sym[:-1]].mean())
for _k, _v in _res.items():
    print(f"{_k:70s} {_v if isinstance(_v, (bool, str)) else (tuple(round(x, 5) for x in _v) if isinstance(_v, tuple) else round(_v, 4))}")
