# Section 6 research: soft-gated Mixture of Experts (MoE).
# Reuses the train-fitted scaler/PCA, BIC-selected GMM gate, hard K-means assignments,
# and the existing global HGB probabilities. Expert inputs remain the original X features;
# only the gate uses the symmetric + context PCA representation.
#
# Soft MoE:
#   r_ik = GMM.predict_proba(P_i)[k], with sum_k r_ik = 1.
#   Expert k is fitted to training rows with sample_weight=r_ik.
#   p(y|x_i) = sum_k r_ik * p_k(y|x_i), then normalized for numerical safety.
# Hard-GMM ablation uses argmax(r_i) to select one of those SAME experts, isolating
# soft versus hard routing at prediction time. K-means hard experts are a separate baseline.
from sklearn.metrics import (f1_score as _s6moe_f1, log_loss, roc_auc_score, average_precision_score)
import time as _s6moe_time

_s6moe_required = ("_s6_gmm", "P_tr", "P_va", "cl_tr", "cl_va", "X_train", "X_val",
                   "y_train", "y_val", "g_val", "P_val_hgb", "CHOSEN_K",
                   "stratified_subsample", "evaluate", "macro_auc", "macro_f1",
                   "cluster_boot_diff", "HistGradientBoostingClassifier", "SEED", "K", "LABELS")
_s6moe_missing = [name for name in _s6moe_required if name not in globals()]
assert not _s6moe_missing, (
    f"Run the earlier Section 6 clustering cell and the existing global HGB cell first; "
    f"missing: {_s6moe_missing}")
assert _s6_gmm.means_.shape[1] == P_tr.shape[1] == P_va.shape[1], (
    "The saved Section 6 GMM and PCA representations do not match; rerun the Section 6 clustering cells.")

# Fixed stratified training-only sample limits expert-fit cost; every arm uses exactly this sample.
_S6MOE_N = min(12_000, len(y_train))
_S6MOE_TRAIN_IDX = stratified_subsample(_S6MOE_N, np.asarray(y_train), seed=SEED + 730)
_S6MOE_XTR = X_train.iloc[_S6MOE_TRAIN_IDX]
_S6MOE_YTR = np.asarray(y_train, dtype=int)[_S6MOE_TRAIN_IDX]
_S6MOE_PTR = np.asarray(P_tr)[_S6MOE_TRAIN_IDX]
_S6MOE_NCOMP = int(_s6_gmm.n_components)
_S6MOE_MAX_ITER = 120
_S6MOE_HGB_KW = dict(learning_rate=0.05, max_iter=_S6MOE_MAX_ITER,
                     early_stopping=False, random_state=SEED)
assert len(_S6MOE_TRAIN_IDX) == len(_S6MOE_YTR) == len(_S6MOE_PTR)
assert set(np.unique(_S6MOE_YTR)) == set(range(K))

# Memberships are obtained from the GMM fitted in the preceding Section 6 research cell.
_S6MOE_RTR = np.asarray(_s6_gmm.predict_proba(_S6MOE_PTR), dtype=float)
_S6MOE_RVA = np.asarray(_s6_gmm.predict_proba(P_va), dtype=float)
for _s6moe_r, _s6moe_name in ((_S6MOE_RTR, "training"), (_S6MOE_RVA, "validation")):
    assert _s6moe_r.shape[1] == _S6MOE_NCOMP and np.isfinite(_s6moe_r).all()
    assert (_s6moe_r >= 0).all() and np.allclose(_s6moe_r.sum(axis=1), 1.0, atol=1e-8), (
        f"{_s6moe_name} GMM membership rows must be normalized probabilities")

_s6moe_fit_seconds = {}
_s6moe_global = HistGradientBoostingClassifier(**_S6MOE_HGB_KW)
_s6moe_t0 = _s6moe_time.perf_counter()
_s6moe_global.fit(_S6MOE_XTR, _S6MOE_YTR)
_s6moe_fit_seconds["shared-sample global HGB"] = _s6moe_time.perf_counter() - _s6moe_t0

def _s6moe_aligned_proba(model, X):
    """Align model.classes_ into the notebook's fixed four-class order."""
    _p = np.asarray(model.predict_proba(X), dtype=float)
    _out = np.zeros((len(X), K), dtype=float)
    _out[:, np.asarray(model.classes_, dtype=int)] = _p
    _den = _out.sum(axis=1, keepdims=True)
    if not np.isfinite(_out).all() or (_den <= 0).any():
        raise ValueError("An expert returned invalid class probabilities")
    return _out / _den

# Existing hard K-means gate: one HGB expert per saved Section 6 cluster.
_S6MOE_KM_TR = np.asarray(cl_tr, dtype=int)[_S6MOE_TRAIN_IDX]
_S6MOE_KM_VA = np.asarray(cl_va, dtype=int)
_s6moe_km_experts, _s6moe_km_info = [], []
_s6moe_t0 = _s6moe_time.perf_counter()
for _s6moe_c in range(CHOSEN_K):
    _s6moe_mask = _S6MOE_KM_TR == _s6moe_c
    _s6moe_yc = _S6MOE_YTR[_s6moe_mask]
    _s6moe_nclass = len(np.unique(_s6moe_yc))
    if _s6moe_mask.sum() < 200 or _s6moe_nclass < 2:
        _s6moe_model = None
        _s6moe_note = "fallback to shared-sample global"
    else:
        _s6moe_model = HistGradientBoostingClassifier(**_S6MOE_HGB_KW)
        _s6moe_model.fit(_S6MOE_XTR.iloc[np.flatnonzero(_s6moe_mask)], _s6moe_yc)
        _s6moe_note = "cluster-local expert"
    _s6moe_km_experts.append(_s6moe_model)
    _s6moe_km_info.append({"gate": "K-means hard", "component": _s6moe_c,
        "n_fit_rows": int(_s6moe_mask.sum()), "effective weight": float(_s6moe_mask.sum()),
        "expert": _s6moe_note})
_s6moe_fit_seconds["K-means hard experts"] = _s6moe_time.perf_counter() - _s6moe_t0

def _s6moe_hard_route(experts, route, X):
    """Route each row to exactly one expert; use shared global only for a too-small expert."""
    _out = np.zeros((len(X), K), dtype=float)
    for _c, _expert in enumerate(experts):
        _mask = np.asarray(route) == _c
        if _mask.any():
            _model = _s6moe_global if _expert is None else _expert
            _out[_mask] = _s6moe_aligned_proba(_model, X.iloc[np.flatnonzero(_mask)])
    return _out

_S6MOE_P_KMEANS_HARD = _s6moe_hard_route(_s6moe_km_experts, _S6MOE_KM_VA, X_val)

# GMM soft experts: all experts see the same training rows, weighted by the row's
# posterior membership in that component. This is not a validation-fitted gate.
_s6moe_gmm_experts, _s6moe_gmm_info = [], []
_s6moe_t0 = _s6moe_time.perf_counter()
for _s6moe_c in range(_S6MOE_NCOMP):
    _s6moe_w = _S6MOE_RTR[:, _s6moe_c]
    if _s6moe_w.sum() <= 0:
        raise ValueError(f"GMM component {_s6moe_c} has zero total training responsibility")
    _s6moe_model = HistGradientBoostingClassifier(**_S6MOE_HGB_KW)
    _s6moe_model.fit(_S6MOE_XTR, _S6MOE_YTR, sample_weight=_s6moe_w)
    _s6moe_gmm_experts.append(_s6moe_model)
    _s6moe_gmm_info.append({"gate": "GMM soft", "component": _s6moe_c,
        "n_fit_rows": len(_S6MOE_YTR), "effective weight": float(_s6moe_w.sum()),
        "expert": "responsibility-weighted HGB"})
_s6moe_fit_seconds["GMM soft experts"] = _s6moe_time.perf_counter() - _s6moe_t0

# Each expert returns a four-class distribution. Stack as (validation row, component, class)
# and take the normalized posterior-weighted sum for the soft MoE.
_S6MOE_EXPERT_P = np.stack([_s6moe_aligned_proba(m, X_val) for m in _s6moe_gmm_experts], axis=1)
_S6MOE_P_SOFT = np.einsum("nk,nkc->nc", _S6MOE_RVA, _S6MOE_EXPERT_P)
_S6MOE_P_SOFT /= _S6MOE_P_SOFT.sum(axis=1, keepdims=True)
# Gate controls reuse the same experts: uniform weights test whether component-specific
# routing matters; shuffled responsibilities test whether row-to-gate alignment matters.
_S6MOE_P_UNIFORM = _S6MOE_EXPERT_P.mean(axis=1)
_S6MOE_GATE_RNG = np.random.default_rng(SEED + 731)
_S6MOE_RVA_SHUFFLED = _S6MOE_RVA[_S6MOE_GATE_RNG.permutation(len(_S6MOE_RVA))]
_S6MOE_P_RANDOM_GATE = np.einsum("nk,nkc->nc", _S6MOE_RVA_SHUFFLED, _S6MOE_EXPERT_P)
_S6MOE_P_RANDOM_GATE /= _S6MOE_P_RANDOM_GATE.sum(axis=1, keepdims=True)
_S6MOE_GMM_HARD_ROUTE = _S6MOE_RVA.argmax(axis=1)
_S6MOE_P_GMM_HARD = _s6moe_hard_route(_s6moe_gmm_experts, _S6MOE_GMM_HARD_ROUTE, X_val)
for _s6moe_p, _s6moe_name in ((_S6MOE_P_SOFT, "soft GMM MoE"),
                              (_S6MOE_P_GMM_HARD, "hard GMM routing")):
    assert np.isfinite(_s6moe_p).all() and (_s6moe_p >= 0).all()
    assert np.allclose(_s6moe_p.sum(axis=1), 1.0, atol=1e-8), (
        f"{_s6moe_name} predictions must be normalized four-class probabilities")

_S6MOE_P_SHARED_GLOBAL = _s6moe_aligned_proba(_s6moe_global, X_val)
_S6MOE_P_EXISTING_GLOBAL = np.asarray(P_val_hgb, dtype=float)
_S6MOE_PREDICTIONS = {
    "existing global HGB (full training set)": _S6MOE_P_EXISTING_GLOBAL,
    "shared-sample global HGB": _S6MOE_P_SHARED_GLOBAL,
    "K-means hard experts": _S6MOE_P_KMEANS_HARD,
    "GMM hard routing (same soft-fitted experts)": _S6MOE_P_GMM_HARD,
    "GMM soft Mixture of Experts": _S6MOE_P_SOFT,
    "uniform expert mixture": _S6MOE_P_UNIFORM,
    "shuffled GMM gate control": _S6MOE_P_RANDOM_GATE,
}
_s6moe_rows = []
for _s6moe_name, _s6moe_p in _S6MOE_PREDICTIONS.items():
    _s6moe_pred = _s6moe_p.argmax(axis=1)
    _s6moe_metrics = evaluate(y_val, _s6moe_p, _s6moe_pred)
    _s6moe_class_f1 = _s6moe_f1(y_val, _s6moe_pred, labels=np.arange(K),
                                average=None, zero_division=0)
    _s6moe_rows.append({"model": _s6moe_name, **_s6moe_metrics,
        **{f"f1_{LABELS[_s6moe_c]}": float(_s6moe_class_f1[_s6moe_c])
           for _s6moe_c in range(K)},
        **{f"AUC_{LABELS[_c]}": float(roc_auc_score(np.asarray(y_val) == _c, _s6moe_p[:, _c]))
           for _c in (2, 3)},
        **{f"AP_{LABELS[_c]}": float(average_precision_score(np.asarray(y_val) == _c, _s6moe_p[:, _c]))
           for _c in (2, 3)},
        "log_loss": float(log_loss(y_val, _s6moe_p, labels=np.arange(K))),
        "fit seconds (MoE/shared model)": {
            "shared-sample global HGB": _s6moe_fit_seconds["shared-sample global HGB"],
            "K-means hard experts": _s6moe_fit_seconds["K-means hard experts"],
            "GMM hard routing (same soft-fitted experts)": _s6moe_fit_seconds["GMM soft experts"],
            "GMM soft Mixture of Experts": _s6moe_fit_seconds["GMM soft experts"],
        }.get(_s6moe_name, np.nan)})
_S6MOE_RESULTS = pd.DataFrame(_s6moe_rows).set_index("model")
display(Markdown("### Soft-gated Mixture of Experts: validation comparison"))
display(_S6MOE_RESULTS.round(4))
display(Markdown("**Expert support and training cost**"))
display(pd.DataFrame(_s6moe_km_info + _s6moe_gmm_info).set_index(["gate", "component"]).round(2))
_S6MOE_ENTROPY = -np.sum(_S6MOE_RVA * np.log(np.maximum(_S6MOE_RVA, 1e-15)), axis=1)
print(f"GMM gate components={_S6MOE_NCOMP}; max-membership q10/median/q90="
      f"{np.quantile(_S6MOE_RVA.max(axis=1), [0.1, 0.5, 0.9]).round(3).tolist()}; "
      f"membership entropy median={np.median(_S6MOE_ENTROPY):.3f}; "
      f"expert-fit sample={len(_S6MOE_YTR):,} train rows; "
      f"HGB max_iter={_S6MOE_MAX_ITER}. The existing global row uses the already-fitted full-training HGB; "
      "the shared-sample global row is the apples-to-apples training-size/iteration control.")

# Paired bootstrap by validation prompt groups for the comparisons below.
# Local helper avoids dependence on whichever duplicate global helper was executed last.
def _s6moe_group_boot_diff(_y, _P1, _P2, _groups, metric, B=1000, seed=SEED):
    _y, _P1, _P2, _groups = map(np.asarray, (_y, _P1, _P2, _groups))
    _uniq = np.unique(_groups)
    _group_rows = {g: np.flatnonzero(_groups == g) for g in _uniq}
    _rng = np.random.default_rng(seed)
    _diffs, _attempts = [], 0
    while len(_diffs) < B and _attempts < 20 * B:
        _attempts += 1
        _draw = _rng.choice(_uniq, size=len(_uniq), replace=True)
        _idx = np.concatenate([_group_rows[g] for g in _draw])
        try:
            _diffs.append(metric(_y[_idx], _P1[_idx]) - metric(_y[_idx], _P2[_idx]))
        except ValueError:
            continue
    if len(_diffs) < B:
        raise ValueError(f"Only {len(_diffs)} valid grouped bootstrap draws out of {B}")
    return float(np.mean(_diffs)), np.percentile(_diffs, [2.5, 97.5])

_s6moe_groups = np.asarray(g_val)
_s6moe_pairs = [
    ("GMM soft Mixture of Experts", "shared-sample global HGB"),
    ("GMM soft Mixture of Experts", "GMM hard routing (same soft-fitted experts)"),
    ("GMM soft Mixture of Experts", "K-means hard experts"),
    ("GMM soft Mixture of Experts", "uniform expert mixture"),
    ("GMM soft Mixture of Experts", "shuffled GMM gate control"),
]
_s6moe_boot_rows = []
_s6moe_rng = np.random.default_rng(SEED)
_s6moe_unique = pd.unique(_s6moe_groups)
_s6moe_rows_by_group = [np.flatnonzero(_s6moe_groups == _g) for _g in _s6moe_unique]
for _s6moe_a, _s6moe_b in _s6moe_pairs:
    _s6moe_pa, _s6moe_pb = _S6MOE_PREDICTIONS[_s6moe_a], _S6MOE_PREDICTIONS[_s6moe_b]
    _s6moe_pred_a, _s6moe_pred_b = _s6moe_pa.argmax(1), _s6moe_pb.argmax(1)
    _s6moe_ci_rows = []
    for _s6moe_metric_name, _s6moe_fn, _s6moe_A, _s6moe_B in (
        ("macro-AUC", macro_auc, _s6moe_pa, _s6moe_pb),
        ("macro-F1", lambda y, Q: macro_f1(y, Q.argmax(1)),
         np.eye(K)[_s6moe_pred_a], np.eye(K)[_s6moe_pred_b]),
    ):
        _s6moe_mean, _s6moe_ci = _s6moe_group_boot_diff(
            np.asarray(y_val), np.asarray(_s6moe_A), np.asarray(_s6moe_B),
            _s6moe_groups, metric=_s6moe_fn, B=1000, seed=SEED)
        _s6moe_ci_rows.append({"comparison": f"{_s6moe_a} - {_s6moe_b}",
            "metric": _s6moe_metric_name, "point delta": float(_s6moe_fn(y_val, _s6moe_A) -
                _s6moe_fn(y_val, _s6moe_B)), "bootstrap mean delta": _s6moe_mean,
            "95% CI low": float(_s6moe_ci[0]), "95% CI high": float(_s6moe_ci[1])})
    _s6moe_boot_rows.extend(_s6moe_ci_rows)
_S6MOE_DELTAS = pd.DataFrame(_s6moe_boot_rows).set_index(["comparison", "metric"])
display(Markdown("**Paired prompt-group bootstrap (1,000 resamples; conditional on fitted models)**"))
display(_S6MOE_DELTAS.round(4))

# Compact plots: headline metrics and per-class F1 on the same validation rows.
_s6moe_plot = _S6MOE_RESULTS[["macro_f1", "macro_auc", "f1_model_a", "f1_model_b", "f1_tie", "f1_both_bad"]]
_s6moe_fig, _s6moe_axes = plt.subplots(1, 2, figsize=(14, 5))
_s6moe_plot[["macro_f1", "macro_auc"]].plot.bar(ax=_s6moe_axes[0], rot=25)
_s6moe_axes[0].set_title("Validation macro-F1 and macro-AUC"); _s6moe_axes[0].set_ylabel("score")
_s6moe_axes[0].grid(axis="y", alpha=0.25)
_s6moe_plot[["f1_model_a", "f1_model_b", "f1_tie", "f1_both_bad"]].plot.bar(
    ax=_s6moe_axes[1], rot=25)
_s6moe_axes[1].set_title("Validation per-class F1"); _s6moe_axes[1].set_ylabel("F1")
_s6moe_axes[1].grid(axis="y", alpha=0.25)
_s6moe_fig.tight_layout(); plt.show()

_s6moe_soft_f1 = float(_S6MOE_RESULTS.loc["GMM soft Mixture of Experts", "macro_f1"])
_s6moe_global_f1 = float(_S6MOE_RESULTS.loc["shared-sample global HGB", "macro_f1"])
_s6moe_hard_f1 = float(_S6MOE_RESULTS.loc["K-means hard experts", "macro_f1"])
print("Readout: compare the soft MoE with the shared-sample global, hard GMM routing, and K-means hard experts. "
      f"Macro-F1 deltas (soft minus shared global / K-means hard) are "
      f"{_s6moe_soft_f1-_s6moe_global_f1:+.4f} / {_s6moe_soft_f1-_s6moe_hard_f1:+.4f}. "
      "Use the paired intervals and macro-AUC/per-class F1 together; these are validation results, "
      "not a test-set estimate. No validation or test labels were used to fit the GMM gate or experts.")
