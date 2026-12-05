# ===== 7.4b POST-HOC EXTENSION (v2): repeated-prompt feature. Added 2026-12-02, AFTER the single test evaluation. =====
# This cell does NOT use X_test / y_test and does NOT call final_report: the notebook test split was used once (cell 173)
# for the frozen v1 method, and v2 is never scored on it. Evidence for v2 is grouped CV (train-only selection, train+val
# estimate) plus one declared validation confirmation; see IMPROVEMENT_RESULTS.md.
#
# v2 = the frozen v1 method (cell 171) + ONE feature, clu_n_other = log1p(number of OTHER rows in the same file whose
# prompt_* and cat_* columns are all identical). No labels, prompt text, prompt_group or model names are used. It is
# transductive: a row's value depends on the other rows of the file it is predicted in. Training rows get it inside their
# grouped-CV fold "files" (about 15.7k rows), the competition rows inside the competition file.
from sklearn.model_selection import StratifiedGroupKFold

V2_WEIGHTS = __V2_WEIGHTS__          # tuned on the 5-seed grouped-CV OOF of v2 on train+val (results/e12_v2_report.json)
FP_COLS = sorted(c for c in comp.columns if c.startswith(("prompt_", "cat_")))   # the 54 raw prompt/category columns


def clu_n_other(frame):
    """log1p of the number of OTHER rows in `frame` with an identical prompt/category fingerprint."""
    fp = pd.util.hash_pandas_object(frame[FP_COLS], index=False)
    return np.log1p(fp.map(fp.value_counts()).to_numpy() - 1).astype("float32")


tv = is_train | is_val                                   # train + validation rows, original order (as in the lab)
tv_idx = np.flatnonzero(tv)
clu_tv = np.zeros(len(tv_idx), "float32")
for _, part in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(tv_idx)), y_all[tv], groups_all[tv]):
    clu_tv[part] = clu_n_other(df.iloc[tv_idx[part]])
clu_all = pd.Series(np.nan, index=range(len(df)), dtype="float32"); clu_all.iloc[tv_idx] = clu_tv
X_train_v2 = X_train.assign(clu_n_other=clu_all[is_train].to_numpy())
X_val_v2 = X_val.assign(clu_n_other=clu_all[is_val].to_numpy())
X_comp_v2 = X_comp.assign(clu_n_other=clu_n_other(comp))
print(f"rows with a repeated prompt fingerprint: train+val {np.mean(clu_tv > 0):.3f}, competition {np.mean(X_comp_v2['clu_n_other'] > 0):.3f}")

t0 = time.time()
v2_model = fit_final(X_train_v2, y_train, g_train, X_val_v2, y_val, g_val, swap_fn=swap_features, swap_perm=SWAP_PERM)
print("v2 trees per seed:", [(s["es_best_iter"], s["refit_trees"]) for s in v2_model.meta["per_seed"]], "| fit seconds:", round(time.time() - t0))
save_model(v2_model, os.path.join(WORK_DIR, "final_model_v2"), V2_WEIGHTS)
P_comp_v2 = v2_model.proba_fn(X_comp_v2)
submission_v2 = make_submission(P_comp_v2, weights=V2_WEIGHTS, path="submission_v2.csv")
print("labels changed vs submission.csv (v1):", int((submission_v2["winner"].to_numpy() != submission["winner"].to_numpy()).sum()))
