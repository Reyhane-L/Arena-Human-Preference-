# Bonus B research experiments (1/2): (a) are model/label disagreements label noise? (b) do classifier chains help?
# Train and validation rows only; the notebook test split is never touched.
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multioutput import ClassifierChain
_t0 = time.time()
_hgb = lambda: HistGradientBoostingClassifier(learning_rate=0.08, max_iter=300, random_state=SEED)

# (a1) Is each label a deterministic function of the prompt? Several battles share an identical (normalised) prompt.
_tv = is_train | is_val
_lab = df.loc[_tv, TAGS + ["cat_if_score"]].astype(int).reset_index(drop=True)
_grp = pd.Series(groups_all[_tv])
_rep = (_grp.map(_grp.value_counts()) >= 2).to_numpy()
_rows = []
for tag in TAGS + ["cat_if_score"]:
    vc = pd.DataFrame({"g": _grp[_rep].to_numpy(), "v": _lab.loc[_rep, tag].to_numpy()}).groupby(["g", "v"]).size()
    n_g = vc.groupby(level=0).sum()
    pairs_same = (vc * (vc - 1)).groupby(level=0).sum()
    a = float((pairs_same / (n_g * (n_g - 1))).mean())            # P(two battles of the same prompt carry the same label)
    _rows.append({"tag": tag, "repeated prompts": len(n_g), "share with conflicting labels": float((vc.groupby(level=0).size() > 1).mean()),
                  "pair agreement a": a,
                  # ceiling for ANY predictor that sees the whole prompt (binary tags only): a <= best accuracy <= (1+sqrt(2a-1))/2
                  "ceiling upper bound": (1 + np.sqrt(max(2 * a - 1, 0))) / 2 if tag != "cat_if_score" else np.nan})
label_consistency = pd.DataFrame(_rows).set_index("tag")
display(label_consistency.round(3))

# (a2) Are CONFIDENT model/label disagreements concentrated on prompts whose labels conflict across battles?
# Cross-fitted (5-fold grouped) boosting probabilities on the unique training prompts.
_first_tr = first & is_train
_g1 = groups_all[_first_tr]
_P_oof = np.zeros(Yp_tr.shape)
for _a, _b in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xp_tr, Yp_tr[:, 0], _g1):
    for j in range(len(TAGS)):
        _P_oof[_b, j] = _hgb().fit(Xp_tr.iloc[_a], Yp_tr[_a, j]).predict_proba(Xp_tr.iloc[_b])[:, 1]
_gtr = pd.Series(groups_all[is_train]); _ltr = df.loc[is_train, TAGS].astype(int).reset_index(drop=True)
_conf_rows = []
for j, tag in enumerate(TAGS):
    conflict = _ltr[tag].groupby(_gtr.to_numpy()).nunique().gt(1)
    size = _gtr.value_counts()
    is_rep = pd.Series(_g1).map(size).to_numpy() >= 2
    conf = pd.Series(_g1).map(conflict).to_numpy().astype(bool)
    p, y = _P_oof[:, j], Yp_tr[:, j]
    dis = ((p >= 0.8) & (y == 0)) | ((p <= 0.2) & (y == 1))
    agr = ((p >= 0.8) & (y == 1)) | ((p <= 0.2) & (y == 0))
    _conf_rows.append({"tag": tag, "OOF AUC": roc_auc_score(y, p),
                       "confident disagreements (repeated prompts)": int((dis & is_rep).sum()),
                       "conflict rate | confident disagreement": conf[dis & is_rep].mean() if (dis & is_rep).any() else np.nan,
                       "confident agreements (repeated prompts)": int((agr & is_rep).sum()),
                       "conflict rate | confident agreement": conf[agr & is_rep].mean() if (agr & is_rep).any() else np.nan})
disagreement_noise = pd.DataFrame(_conf_rows).set_index("tag")
display(disagreement_noise.round(3))
_d = disagreement_noise
_pool_dis = (_d["conflict rate | confident disagreement"] * _d["confident disagreements (repeated prompts)"]).sum() / _d["confident disagreements (repeated prompts)"].sum()
_pool_agr = (_d["conflict rate | confident agreement"] * _d["confident agreements (repeated prompts)"]).sum() / _d["confident agreements (repeated prompts)"].sum()
print(f"pooled over tags: conflicting labels on {_pool_dis:.3f} of confident disagreements vs {_pool_agr:.3f} of confident agreements")

# (b) Classifier chains (3 random orders, cross-validated chain inputs) vs independent per-tag boosting, on validation prompts.
_P_ind = np.column_stack([_hgb().fit(Xp_tr, Yp_tr[:, j]).predict_proba(Xp_va)[:, 1] for j in range(len(TAGS))])
_P_chain = np.mean([ClassifierChain(_hgb(), order="random", cv=3, chain_method="predict_proba", random_state=s)
                    .fit(Xp_tr, Yp_tr).predict_proba(Xp_va) for s in range(3)], axis=0)
def _cross_fit_pred(P):
    out = np.empty_like(P, dtype=bool)
    for j in range(P.shape[1]):
        for fit_part, apply_part in ((half, ~half), (~half, half)):
            out[apply_part, j] = P[apply_part, j] >= tune_threshold(Yp_va[fit_part, j], P[fit_part, j])
    return out
_B_ind, _B_chain = _cross_fit_pred(_P_ind), _cross_fit_pred(_P_chain)
def _summ(P, B):
    return {"mean AUC": np.mean([roc_auc_score(Yp_va[:, j], P[:, j]) for j in range(len(TAGS))]),
            "mean F1 (tuned)": np.mean([f1_score(Yp_va[:, j], B[:, j]) for j in range(len(TAGS))]),
            "exact match (all 10 tags)": np.mean((B == Yp_va.astype(bool)).all(1))}
_rng = np.random.default_rng(SEED); _n = len(Yp_va); _diffs = []
for _ in range(300):                                       # rows are unique prompts -> row bootstrap = prompt bootstrap
    i = _rng.integers(0, _n, _n)
    _diffs.append([np.mean([roc_auc_score(Yp_va[i, j], _P_chain[i, j]) - roc_auc_score(Yp_va[i, j], _P_ind[i, j]) for j in range(len(TAGS))]),
                   np.mean((_B_chain[i] == Yp_va[i].astype(bool)).all(1)) - np.mean((_B_ind[i] == Yp_va[i].astype(bool)).all(1))])
_diffs = np.array(_diffs)
chain_table = pd.DataFrame({"independent": _summ(_P_ind, _B_ind), "classifier chains (3 orders)": _summ(_P_chain, _B_chain)}).T
display(chain_table.round(4))
print(f"chains - independent: mean AUC {chain_table.iloc[1, 0] - chain_table.iloc[0, 0]:+.4f} "
      f"[{np.quantile(_diffs[:, 0], .025):+.4f}, {np.quantile(_diffs[:, 0], .975):+.4f}], "
      f"exact match {chain_table.iloc[1, 2] - chain_table.iloc[0, 2]:+.4f} "
      f"[{np.quantile(_diffs[:, 1], .025):+.4f}, {np.quantile(_diffs[:, 1], .975):+.4f}]")
print(f"cell time {time.time() - _t0:.0f}s")
