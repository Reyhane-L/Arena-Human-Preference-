# Bonus B research experiment (2/2): can PREDICTED tags replace the real cat_* labels in the vote model?
# If so, the whole pipeline runs without the language model that produced the cat_* labels.
# Design: 5-fold grouped CV on TRAIN battles only (validation and test untouched). Three arms of the same vote model
# (section 3 `booster`, test-time A/B averaging): real tags, predicted tags, no tags. The taggers (10 binary + 1 regressor
# for cat_if_score) are trained only on the training folds' unique prompts; training rows get INNER cross-fitted
# predictions, so the vote model never sees tags predicted by a tagger that saw that row's labels.
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, log_loss
_t0 = time.time()
CAT_COLS = TAGS + ["cat_if_score"]
_ytag = df.loc[is_train, CAT_COLS].astype(float).reset_index(drop=True)
_Xp = X_train[PROMPT_FEATS]


def _fit_predict_tags(fit_idx, pred_idx):
    """Train taggers on the unique prompts among fit_idx; return predicted CAT_COLS for pred_idx."""
    u = fit_idx[~pd.Series(g_train[fit_idx]).duplicated().to_numpy()]
    out = np.zeros((len(pred_idx), len(CAT_COLS)))
    for j, c in enumerate(CAT_COLS):
        if c == "cat_if_score":
            m = HistGradientBoostingRegressor(learning_rate=0.08, max_iter=300, random_state=SEED)
            out[:, j] = m.fit(_Xp.iloc[u], _ytag.loc[u, c]).predict(_Xp.iloc[pred_idx])
        else:
            m = HistGradientBoostingClassifier(learning_rate=0.08, max_iter=300, random_state=SEED)
            out[:, j] = m.fit(_Xp.iloc[u], _ytag.loc[u, c].astype(int)).predict_proba(_Xp.iloc[pred_idx])[:, 1]
    return out


_folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_train, y_train, g_train))
_arms = ("real tags", "predicted tags", "no tags")
P_tags = {a: np.zeros((len(y_train), K)) for a in _arms}
for k, (tr, te) in enumerate(_folds):
    Xpred = X_train.copy()
    Xpred[CAT_COLS] = Xpred[CAT_COLS].astype("float64")          # predicted tags are probabilities / expected scores
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 1).split(tr, y_train[tr], g_train[tr]):
        Xpred.iloc[tr[b], [Xpred.columns.get_loc(c) for c in CAT_COLS]] = _fit_predict_tags(tr[a], tr[b])
    Xpred.iloc[te, [Xpred.columns.get_loc(c) for c in CAT_COLS]] = _fit_predict_tags(tr, te)
    for arm, XX in (("real tags", X_train), ("predicted tags", Xpred), ("no tags", X_train.drop(columns=CAT_COLS))):
        m = booster(SEED).fit(XX.iloc[tr], y_train[tr])
        Xte = XX.iloc[te]
        P_tags[arm][te] = (m.predict_proba(Xte) + m.predict_proba(swap_features(Xte))[:, SWAP_PERM]) / 2
    print(f"fold {k} done ({time.time() - _t0:.0f}s)")


def _nested_f1(P):
    pred = np.empty(len(y_train), dtype=int)
    for k, (_, te) in enumerate(_folds):
        rest = np.setdiff1d(np.arange(len(y_train)), te)
        pred[te] = apply_weights(P[te], tune_class_weights(P[rest], y_train[rest]))
    return pred

_pred = {a: _nested_f1(P_tags[a]) for a in _arms}
_ap = lambda y, s: average_precision_score(y, s)
_metrics = {"log loss": lambda idx, P, pr: log_loss(y_train[idx], P[idx], labels=range(K)),
            "macro-AUC": lambda idx, P, pr: macro_auc(y_train[idx], P[idx]),
            "tie AP": lambda idx, P, pr: _ap(y_train[idx] == 2, P[idx, 2]),
            "both_bad AP": lambda idx, P, pr: _ap(y_train[idx] == 3, P[idx, 3]),
            "macro-F1 (nested weights)": lambda idx, P, pr: macro_f1(y_train[idx], pr[idx])}
_all = np.arange(len(y_train))
tag_vote_table = pd.DataFrame({a: {m: f(_all, P_tags[a], _pred[a]) for m, f in _metrics.items()} for a in _arms}).T
display(tag_vote_table.round(4))
# paired prompt-group bootstrap of the differences
_ug, _inv = np.unique(g_train, return_inverse=True)
_members = pd.Series(np.arange(len(g_train))).groupby(_inv).apply(np.array).to_numpy()
_rng = np.random.default_rng(SEED); _B = []
for _ in range(200):
    idx = np.concatenate(_members[_rng.integers(0, len(_ug), len(_ug))])
    _B.append({(a, m): f(idx, P_tags[a], _pred[a]) - f(idx, P_tags["real tags"], _pred["real tags"])
               for a in ("predicted tags", "no tags") for m, f in _metrics.items()})
_B = pd.DataFrame(_B)
tag_vote_diff = pd.DataFrame({f"{a} - real tags": {m: f"{tag_vote_table.loc[a, m] - tag_vote_table.loc['real tags', m]:+.4f} "
                                                        f"[{_B[(a, m)].quantile(.025):+.4f}, {_B[(a, m)].quantile(.975):+.4f}]"
                                                    for m in _metrics} for a in ("predicted tags", "no tags")})
display(tag_vote_diff)
print(f"cell time {time.time() - _t0:.0f}s")
