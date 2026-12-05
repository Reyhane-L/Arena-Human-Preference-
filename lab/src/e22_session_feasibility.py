"""E22: label-free feasibility of session / voter linking. Research only; nothing here feeds a model or a submission.
Competition rows: FEATURES ONLY (no labels exist or are sought). Labelled analysis uses train+val only (never the notebook
test split). Output: results/e22_session_feasibility.json"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
from features import Data
D = Data('data/slim.parquet')
tv = D.df[D.is_train | D.is_val].reset_index(drop=True)          # original file order, notebook test rows excluded
comp = pd.read_csv('data/test_features.csv')
FP = sorted(c for c in comp.columns if c.startswith(('prompt_', 'cat_')))
fp_tv = pd.util.hash_pandas_object(tv[FP], index=False).to_numpy()
fp_c = pd.util.hash_pandas_object(comp[FP], index=False).to_numpy()
pg = tv['prompt_group'].to_numpy(); yv = tv['winner'].to_numpy()
out = {'n_trainval': len(tv), 'n_comp': len(comp), 'n_fp_cols': len(FP)}

# (a) how well does the feature fingerprint identify a prompt? (train+val, prompt_group known there)
d = pd.DataFrame({'fp': fp_tv, 'pg': pg})
pairs_fp = d.groupby('fp').size(); pairs_fp = int((pairs_fp * (pairs_fp - 1) // 2).sum())
pairs_both = d.groupby(['fp', 'pg']).size(); pairs_both = int((pairs_both * (pairs_both - 1) // 2).sum())
pairs_pg = d.groupby('pg').size(); pairs_pg = int((pairs_pg * (pairs_pg - 1) // 2).sum())
out['fp_precision_same_prompt'] = pairs_both / pairs_fp if pairs_fp else None   # same fp -> same prompt
out['fp_recall_same_prompt'] = pairs_both / pairs_pg if pairs_pg else None      # same prompt -> same fp
out['tv_rows_with_repeat_fp'] = float((d.fp.map(d.fp.value_counts()) > 1).mean())

# (b) cross-file overlap (label-free count only): competition rows whose fingerprint occurs in train+val
in_tv = np.isin(fp_c, fp_tv)
out['comp_rows_fp_in_trainval'] = float(in_tv.mean())
out['comp_rows_with_repeat_fp_within_comp'] = float((pd.Series(fp_c).map(pd.Series(fp_c).value_counts()) > 1).mean())
nontrivial = (comp['prompt_word_count'] > 5).to_numpy()   # short prompts ("hi") collide by chance
out['comp_rows_fp_in_trainval_prompt_gt5_words'] = float(in_tv[nontrivial].mean())

# (c) does file order carry session structure? adjacency of identical prompts vs a random-order expectation
def adjacency(keys):
    k = pd.Series(keys); obs = float((k.values[1:] == k.values[:-1]).mean())
    p = k.value_counts(normalize=True).to_numpy(); exp = float((p ** 2).sum())
    return {'observed': obs, 'random_order_expected': exp, 'ratio': obs / exp if exp else None}
out['adjacent_same_fp_comp'] = adjacency(fp_c)
out['adjacent_same_prompt_trainval'] = adjacency(pg)
out['adjacent_same_fp_trainval'] = adjacency(fp_tv)
out['comp_row_id_is_0..n-1'] = bool((comp['row_id'].to_numpy() == np.arange(len(comp))).all())

# (d) train+val only: does a neighbour in file order predict the vote beyond its own prompt? (voter-history proxy)
cls = ['model_a', 'model_b', 'tie', 'both_bad']; yi = pd.Series(yv).map({c: i for i, c in enumerate(cls)}).to_numpy()
prior = np.bincount(yi, minlength=4) / len(yi); chance = float((prior ** 2).sum())
nxt_diff = pg[1:] != pg[:-1]
out['label_agreement_adjacent_different_prompt'] = float((yi[1:] == yi[:-1])[nxt_diff].mean())
out['label_agreement_chance'] = chance
same = pg[1:] == pg[:-1]
out['label_agreement_adjacent_same_prompt'] = float((yi[1:] == yi[:-1])[same].mean()) if same.any() else None
# symmetric outcome (tie/both_bad) persistence for adjacent, different-prompt rows
sym = yi >= 2
out['sym_rate'] = float(sym.mean())
out['P(sym | previous row sym, different prompt)'] = float(sym[1:][nxt_diff & sym[:-1]].mean())
out['P(sym | previous row not sym, different prompt)'] = float(sym[1:][nxt_diff & ~sym[:-1]].mean())
json.dump(out, open('results/e22_session_feasibility.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
