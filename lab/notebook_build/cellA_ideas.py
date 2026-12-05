# Bonus A research experiments. Train / validation only; the notebook test split is never used.
# Model names appear here only as the SUBJECT of study (rule 4); the final vote model of Section 7 never uses them.
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, log_loss
_t0 = time.time()
_lgbm = lambda n_classes, seed=SEED: lgb.LGBMClassifier(n_estimators=200, learning_rate=0.08, num_leaves=31, subsample=0.8,
                                                     subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                                     verbose=-1, n_jobs=N_JOBS)

# ---------------------------------------------------------------- (3) how many features identify the provider?
_rank_model = _lgbm(len(PROVIDERS)).set_params(importance_type="gain").fit(resp.loc[rtr, RESP_FEATS], yp[rtr])
_feat_rank = pd.Series(_rank_model.feature_importances_, index=RESP_FEATS).sort_values(ascending=False)
_maj = np.mean(yp[rva] == np.bincount(yp[rtr]).argmax())
_curve = []
for k in (1, 2, 4, 8, 16, len(RESP_FEATS)):
    cols = list(_feat_rank.index[:k])
    m = _lgbm(len(PROVIDERS)).fit(resp.loc[rtr, cols], yp[rtr])
    pr = m.predict(resp.loc[rva, cols])
    _curve.append({"k": k, "accuracy": np.mean(pr == yp[rva]), "macro-F1": f1_score(yp[rva], pr, average="macro"),
                   "features added": ", ".join(cols[-1:] if k > 1 else cols) if k <= 16 else "(all)"})
provider_feature_curve = pd.DataFrame(_curve).set_index("k")
print(f"majority-provider accuracy {_maj:.4f}; LightGBM provider model with the top-k features (ranked by gain on train):")
display(provider_feature_curve.round(4))

# ---------------------------------------------------------------- (2) are versions of one provider distinguishable?
_pairs = [("claude-opus-4-20250514", "claude-opus-4-20250514-thinking-16k"),
          ("claude-sonnet-4-20250514", "claude-sonnet-4-20250514-thinking-32k"),
          ("claude-3-7-sonnet-20250219", "claude-3-7-sonnet-20250219-thinking-32k"),
          ("qwen3-235b-a22b-no-thinking", "qwen3-235b-a22b"),
          ("gemini-2.5-flash", "gemini-2.5-flash-lite-preview-06-17-thinking"),
          ("gpt-4.1-2025-04-14", "gpt-4.1-mini-2025-04-14")]
_ver_rows = []
for m0, m1 in _pairs:
    sel = resp["model"].isin([m0, m1]).to_numpy()
    tr, va = sel & rtr, sel & rva
    if tr.sum() < 200 or va.sum() < 100:
        _ver_rows.append({"version pair": f"{m0} vs {m1}", "train n": int(tr.sum()), "val n": int(va.sum()), "AUC": np.nan}); continue
    yb = (resp["model"] == m1).to_numpy()
    p = HistGradientBoostingClassifier(learning_rate=0.08, max_iter=300, random_state=SEED) \
        .fit(resp.loc[tr, RESP_FEATS], yb[tr]).predict_proba(resp.loc[va, RESP_FEATS])[:, 1]
    rng = np.random.default_rng(SEED); yv = yb[va]
    boots = [roc_auc_score(yv[i], p[i]) for i in (rng.integers(0, len(yv), len(yv)) for _ in range(300)) if len(np.unique(yv[i])) == 2]
    _ver_rows.append({"version pair": f"{m0} vs {m1}", "train n": int(tr.sum()), "val n": int(va.sum()),
                      "AUC": roc_auc_score(yv, p), "CI low": np.quantile(boots, .025), "CI high": np.quantile(boots, .975)})
version_table = pd.DataFrame(_ver_rows).set_index("version pair")
print("Telling two versions of the same model apart from one response (HGB, validation responses; bootstrap CI):")
display(version_table.round(3))

# ---------------------------------------------------------------- (1) predicted provider as a feature of the vote model
# 5-fold grouped CV on TRAIN battles. The provider model is trained only on responses of the training folds; training
# battles get INNER cross-fitted provider probabilities. Provider features enter as A-B differences (antisymmetric) and
# A+B sums (symmetric), so swapping A and B negates the differences, exactly like the d_* columns.
_prov_idx = {p: i for i, p in enumerate(PROVIDERS)}
_bat = df.loc[is_train].reset_index(drop=True)
_pa = _bat["model_a"].map(model_to_provider).map(_prov_idx)
_pb = _bat["model_b"].map(model_to_provider).map(_prov_idx)
_side_cols = [(a, b, name) for a, b, name in PAIRS]
_XA = _bat[[a for a, _, _ in _side_cols]].astype(float).set_axis(RESP_FEATS, axis=1)
_XB = _bat[[b for _, b, _ in _side_cols]].astype(float).set_axis(RESP_FEATS, axis=1)
_known = (_pa.notna() & _pb.notna()).to_numpy()
_D_COLS = [f"d_prov_{p}" for p in PROVIDERS]; _S_COLS = [f"s_prov_{p}" for p in PROVIDERS]


def _provider_probs(fit_rows, pred_rows):
    """Train the provider model on both responses of fit_rows (known providers); return P(provider) for A and B of pred_rows."""
    fr = fit_rows[_known[fit_rows]]
    Xf = pd.concat([_XA.iloc[fr], _XB.iloc[fr]]); yf = np.concatenate([_pa.iloc[fr], _pb.iloc[fr]]).astype(int)
    m = _lgbm(len(PROVIDERS)).fit(Xf, yf)
    def full(P):
        out = np.zeros((len(P), len(PROVIDERS))); out[:, m.classes_] = P; return out
    return full(m.predict_proba(_XA.iloc[pred_rows])), full(m.predict_proba(_XB.iloc[pred_rows]))


def _with_provider(X, PA, PB):
    Z = X.copy()
    Z[_D_COLS] = PA - PB
    Z[_S_COLS] = PA + PB
    return Z


def _swap_with_provider(Z):
    S = swap_features(Z)
    S[_D_COLS] = -Z[_D_COLS].to_numpy()
    return S


_folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_train, y_train, g_train))
_PA_pred, _PB_pred = np.zeros((len(y_train), len(PROVIDERS))), np.zeros((len(y_train), len(PROVIDERS)))
_PA_true = np.eye(len(PROVIDERS))[_pa.fillna(0).astype(int)] * _known[:, None]
_PB_true = np.eye(len(PROVIDERS))[_pb.fillna(0).astype(int)] * _known[:, None]
_arms = ("no provider", "predicted provider", "true provider (oracle)")
P_prov = {a: np.zeros((len(y_train), K)) for a in _arms}
_Xtr_r = X_train.reset_index(drop=True)
for k, (tr, te) in enumerate(_folds):
    PA_k, PB_k = np.zeros_like(_PA_pred), np.zeros_like(_PB_pred)
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 1).split(tr, y_train[tr], g_train[tr]):
        PA_k[tr[b]], PB_k[tr[b]] = _provider_probs(tr[a], tr[b])
    PA_k[te], PB_k[te] = _provider_probs(tr, te)
    _PA_pred[te], _PB_pred[te] = PA_k[te], PB_k[te]
    for arm, XX in (("no provider", _Xtr_r), ("predicted provider", _with_provider(_Xtr_r, PA_k, PB_k)),
                    ("true provider (oracle)", _with_provider(_Xtr_r, _PA_true, _PB_true))):
        m = booster(SEED).fit(XX.iloc[tr], y_train[tr])
        Xte = XX.iloc[te]
        Xsw = swap_features(Xte) if arm == "no provider" else _swap_with_provider(Xte)
        P_prov[arm][te] = (m.predict_proba(Xte) + m.predict_proba(Xsw)[:, SWAP_PERM]) / 2
    print(f"fold {k} done ({time.time() - _t0:.0f}s)")

_side_acc = np.mean(np.concatenate([_PA_pred[_known].argmax(1) == _pa[_known], _PB_pred[_known].argmax(1) == _pb[_known]]))
print(f"cross-fitted provider accuracy on training responses: {_side_acc:.4f}")


def _nested(P):
    pred = np.empty(len(y_train), dtype=int)
    for _, te in _folds:
        rest = np.setdiff1d(np.arange(len(y_train)), te)
        pred[te] = apply_weights(P[te], tune_class_weights(P[rest], y_train[rest]))
    return pred

_prd = {a: _nested(P_prov[a]) for a in _arms}
_M = {"log loss": lambda i, P, pr: log_loss(y_train[i], P[i], labels=range(K)),
      "macro-AUC": lambda i, P, pr: macro_auc(y_train[i], P[i]),
      "tie AP": lambda i, P, pr: average_precision_score(y_train[i] == 2, P[i, 2]),
      "both_bad AP": lambda i, P, pr: average_precision_score(y_train[i] == 3, P[i, 3]),
      "macro-F1 (nested weights)": lambda i, P, pr: macro_f1(y_train[i], pr[i])}
_all = np.arange(len(y_train))
provider_vote_table = pd.DataFrame({a: {m: f(_all, P_prov[a], _prd[a]) for m, f in _M.items()} for a in _arms}).T
display(provider_vote_table.round(4))
_ug, _inv = np.unique(g_train, return_inverse=True)
_mem = pd.Series(np.arange(len(g_train))).groupby(_inv).apply(np.array).to_numpy()
_rng = np.random.default_rng(SEED); _Bs = []
for _ in range(200):
    i = np.concatenate(_mem[_rng.integers(0, len(_ug), len(_ug))])
    _Bs.append({(a, m): f(i, P_prov[a], _prd[a]) - f(i, P_prov["no provider"], _prd["no provider"])
                for a in _arms[1:] for m, f in _M.items()})
_Bs = pd.DataFrame(_Bs)
display(pd.DataFrame({f"{a} - no provider": {m: f"{provider_vote_table.loc[a, m] - provider_vote_table.loc['no provider', m]:+.4f} "
                                                  f"[{_Bs[(a, m)].quantile(.025):+.4f}, {_Bs[(a, m)].quantile(.975):+.4f}]"
                                              for m in _M} for a in _arms[1:]}))
print(f"cell time {time.time() - _t0:.0f}s")
