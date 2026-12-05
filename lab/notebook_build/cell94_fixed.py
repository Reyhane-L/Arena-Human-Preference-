_anti_cell_t0 = time.perf_counter()
# Section 3 research experiment: exact antisymmetry and canonical orientation.
# Uses SMOKE from the shared Section 3 helper cell and validation rows only.
from scipy.special import expit


def make_pair_objective(n, ysign, loss_history=None):
    """Custom logistic loss on margins g(x)-g(swap(x)); LightGBM row order is [x; swap(x)]."""
    ysign = np.asarray(ysign, dtype=float)
    if ysign.shape != (n,) or not np.isin(ysign, [-1.0, 1.0]).all():
        raise ValueError("ysign must be an aligned vector containing only -1 and +1")

    def obj(y_true, y_pred):
        y_pred = np.asarray(y_pred, dtype=float)
        if y_pred.shape != (2*n,):
            raise ValueError("custom objective expected stacked original/swap predictions")
        margin = y_pred[:n] - y_pred[n:]
        prob_correct = expit(ysign * margin)
        gm = -ysign * (1.0 - prob_correct)
        # The true Hessian has off-diagonal terms; this positive diagonal approximation is stable.
        h = np.maximum(prob_correct * (1.0 - prob_correct), 1e-6)
        if loss_history is not None:
            loss_history.append(float(np.logaddexp(0.0, -ysign * margin).mean()))
        return np.concatenate([gm, -gm]), np.concatenate([h, h])
    return obj


# Finite-difference check of the custom objective's gradient on synthetic paired scores.
_rng_pair = np.random.default_rng(SEED)
_n_pair = 9
_ysign_pair = _rng_pair.choice([-1.0, 1.0], size=_n_pair)
_raw_pair = _rng_pair.normal(size=2*_n_pair)
_obj_pair = make_pair_objective(_n_pair, _ysign_pair)
_g_pair, _h_pair = _obj_pair(np.zeros(2*_n_pair), _raw_pair)

def _pair_loss(raw):
    margin = raw[:_n_pair] - raw[_n_pair:]
    return float(np.logaddexp(0.0, -_ysign_pair * margin).sum())

_fd_eps = 1e-6
_fd_grad = np.array([(_pair_loss(_raw_pair + np.eye(2*_n_pair)[j]*_fd_eps)
                      - _pair_loss(_raw_pair - np.eye(2*_n_pair)[j]*_fd_eps)) / (2*_fd_eps)
                     for j in range(2*_n_pair)])
_pair_grad_error = float(np.max(np.abs(_fd_grad - _g_pair)))
assert _pair_grad_error < 1e-6, f"pair-objective gradient check failed: {_pair_grad_error}"
print(f"AntiBooster objective finite-difference max error: {_pair_grad_error:.2e}")


class AntiBooster:
    def __init__(self, seed=SEED, **params):
        self.seed = seed
        self.params = dict(n_estimators=60 if SMOKE else 400, learning_rate=0.05, num_leaves=31,
                           subsample=1.0, colsample_bytree=0.8, random_state=seed,
                           verbose=-1, n_jobs=N_JOBS)
        self.params.update(params)
        if self.params.get("subsample") != 1.0:
            raise ValueError("AntiBooster requires subsample=1.0 so paired rows are not bagged apart")

    def fit(self, X_dec, y_dec):
        if not HAS_LGB:
            raise RuntimeError("AntiBooster requires LightGBM; the installed fallback cannot run this custom objective")
        y_dec = np.asarray(y_dec, dtype=int)
        if len(X_dec) != len(y_dec) or not np.isin(y_dec, [0, 1]).all():
            raise ValueError("X_dec and binary decisive labels 0/1 must align")
        n = len(X_dec)
        ysign = np.where(y_dec == 0, 1.0, -1.0)
        X_stack = pd.concat([X_dec, swap_features(X_dec)], axis=0, ignore_index=True)
        self.loss_history_ = []
        objective = make_pair_objective(n, ysign, self.loss_history_)
        # sklearn API probe below verifies objective=callable and raw-score prediction for this version.
        self.g_ = lgb.LGBMRegressor(objective=objective, **self.params)
        self.g_.fit(X_stack, np.zeros(2*n, dtype=float))
        return self

    def theta(self, X):
        return self.g_.predict(X, raw_score=True) - self.g_.predict(swap_features(X), raw_score=True)

    def p_A(self, X):
        return expit(self.theta(X))


def binary_booster(seed=SEED):
    """Same tree count/rate/leaves/feature fraction as AntiBooster, with no row bagging."""
    if HAS_LGB:
        return lgb.LGBMClassifier(n_estimators=60 if SMOKE else 400, learning_rate=0.05,
                                  num_leaves=31, subsample=1.0, colsample_bytree=0.8,
                                  random_state=seed, verbose=-1, n_jobs=N_JOBS)
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=60 if SMOKE else 400,
                                         random_state=seed)


def _canonical_flip(X, score_fn, tol=1e-12):
    """Use the score sign; resolve exact/near-zero ties by an antisymmetric lexicographic key."""
    scores = np.asarray(score_fn(X), dtype=float).reshape(-1)
    if len(scores) != len(X):
        raise ValueError("score_fn must return one score per row")
    flip = scores < -tol
    tie_rows = np.flatnonzero(np.abs(scores) <= tol)
    if len(tie_rows):
        D = X.iloc[tie_rows][ANTI_COLS].to_numpy(dtype=float)
        nonzero = np.abs(D) > tol
        has_key = nonzero.any(axis=1)
        first = np.argmax(nonzero, axis=1)
        rows = np.flatnonzero(has_key)
        flip[tie_rows[rows]] = D[rows, first[rows]] < 0
        # If all antisymmetric features are zero, x == swap(x); either orientation is identical.
    return flip, scores


def canon_fit(make, Xtr, ytr, score_fn):
    ytr = np.asarray(ytr, dtype=int)
    if len(Xtr) != len(ytr):
        raise ValueError("Xtr and ytr must have aligned rows")
    flip, _ = _canonical_flip(Xtr, score_fn)
    Xc = Xtr.copy()
    rows = np.flatnonzero(flip)
    if len(rows):
        Xc.iloc[rows, :] = swap_features(Xtr.iloc[rows, :]).to_numpy()
    yc = np.where(flip, swap_labels(ytr), ytr)
    return make().fit(Xc, yc)


def canon_predict_proba(model, X, score_fn):
    flip, _ = _canonical_flip(X, score_fn)
    Xc = X.copy()
    rows = np.flatnonzero(flip)
    if len(rows):
        Xc.iloc[rows, :] = swap_features(X.iloc[rows, :]).to_numpy()
    P = model.predict_proba(Xc)
    P[flip] = P[flip][:, SWAP_PERM]
    # Fix (2026-12-04): rows whose antisymmetric features are all zero satisfy x == swap(x). Both orientations are the
    # same input, so exact invariance requires P(A) == P(B) there; average the two class orders on exactly these rows.
    fixed = ~(np.abs(X[ANTI_COLS].to_numpy(dtype=float)) > 1e-12).any(axis=1)
    if fixed.any():
        P[fixed] = (P[fixed] + P[fixed][:, SWAP_PERM]) / 2
    return P


# Small live LightGBM compatibility probe: callable objective in constructor and raw-score API.
if HAS_LGB:
    _probe_X = pd.DataFrame({"d": np.array([1., -1., 2., -2., -1., 1., -2., 2.]),
                             "s": np.arange(8, dtype=float)})
    _probe_y = np.zeros(8, dtype=float)
    _probe_obj = make_pair_objective(4, np.array([1., -1., 1., -1.]))
    # This 8-row probe must lower LightGBM’s default 20-row leaf minimum; otherwise it prefilters every feature.
    _probe_model = lgb.LGBMRegressor(objective=_probe_obj, n_estimators=2, learning_rate=0.1,
                                     num_leaves=3, min_child_samples=1, subsample=1.0,
                                     n_jobs=N_JOBS, verbose=-1)
    _probe_model.fit(_probe_X, _probe_y)
    _probe_raw = _probe_model.predict(_probe_X, raw_score=True)
    _probe_default = _probe_model.predict(_probe_X)
    _raw_probe_gap = float(np.max(np.abs(_probe_raw - _probe_default)))
    assert np.isfinite(_probe_raw).all() and _raw_probe_gap < 1e-10
    print(f"LightGBM {lgb.__version__}: callable objective accepted; regressor raw/default gap={_raw_probe_gap:.2e}; n_jobs accepted")
else:
    print("LightGBM unavailable: AntiBooster API probe and fit are skipped.")


# Choose complete validation groups in smoke mode. Training groups are also sampled whole.
if SMOKE:
    _anti_itr = _smoke_group_indices(g_train, y_train, 5000, SEED)
    _anti_iva = _smoke_group_indices(g_val, y_val, 2500, SEED + 7)
    _anti_Xtr, _anti_ytr = X_train.iloc[_anti_itr], y_train[_anti_itr]
    _anti_Xva, _anti_yva, _anti_gva = X_val.iloc[_anti_iva], y_val[_anti_iva], g_val[_anti_iva]
else:
    _anti_Xtr, _anti_ytr = X_train, y_train
    _anti_Xva, _anti_yva, _anti_gva = X_val, y_val, g_val
_anti_dec_tr = _anti_ytr < 2
_anti_dec_va = _anti_yva < 2
_Xd_tr, _yd_tr = _anti_Xtr.iloc[np.flatnonzero(_anti_dec_tr)], _anti_ytr[_anti_dec_tr]
_Xd_va = _anti_Xva.iloc[np.flatnonzero(_anti_dec_va)]
_yd_va, _gd_va = _anti_yva[_anti_dec_va], _anti_gva[_anti_dec_va]
if not HAS_LGB:
    raise RuntimeError("Cannot run this experiment: LightGBM is required for the paired custom objective.")

_fit_t0 = time.perf_counter()
ab = AntiBooster(seed=SEED).fit(_Xd_tr, _yd_tr)
_antiboost_fit_s = time.perf_counter() - _fit_t0
_pred_t0 = time.perf_counter()
_theta_ab = ab.theta(_Xd_va)
_p_ab = expit(_theta_ab)
_antiboost_pred_s = time.perf_counter() - _pred_t0
_theta_sw = ab.theta(swap_features(_Xd_va))
assert np.max(np.abs(_theta_ab + _theta_sw)) < 1e-9

# Reuse the train-fitted antisymmetric logistic from Section 3.4 on the same decisive validation rows.
_p_lr = sym_lr.predict_proba(anti_scaler.transform(_Xd_va[ANTI_COLS]))[:, 1]

_fit_t0 = time.perf_counter()
_bin_model = binary_booster(SEED).fit(_Xd_tr, (_yd_tr == 0).astype(int))
_plain_fit_s = time.perf_counter() - _fit_t0
_pred_t0 = time.perf_counter()
_p_plain = _bin_model.predict_proba(_Xd_va)[:, 1]
_p_plain_sw = _bin_model.predict_proba(swap_features(_Xd_va))[:, 1]
_p_plain_tta = (_p_plain + 1.0 - _p_plain_sw) / 2.0
_plain_pred_s = time.perf_counter() - _pred_t0


def _binary_metrics(y, p):
    return {"AUC": bin_auc(y, p), "accuracy@0.5": float(np.mean((p >= 0.5) == y)),
            "log_loss": float(log_loss(y, p, labels=[0, 1]))}

_binary_rows = []
for _name, _p, _fit_s, _pred_s in [
        ("AntiBooster", _p_ab, _antiboost_fit_s, _antiboost_pred_s),
        ("antisymmetric logistic", _p_lr, np.nan, np.nan),
        ("plain binary booster", _p_plain, _plain_fit_s, _plain_pred_s),
        ("plain booster + TTA", _p_plain_tta, _plain_fit_s, _plain_pred_s)]:
    _binary_rows.append({"model": _name, **_binary_metrics((_yd_va == 0).astype(int), _p),
                         "fit_s": _fit_s, "predict_s": _pred_s})
_binary_table = pd.DataFrame(_binary_rows).set_index("model")
display(_binary_table.round(4))

_pair_boot_rows = []
for _name, _p in [("antisymmetric logistic", _p_lr), ("plain binary booster", _p_plain),
                  ("plain booster + TTA", _p_plain_tta)]:
    _target = (_yd_va == 0).astype(int)
    _p1 = np.asarray(_p, dtype=float).reshape(-1)
    _P_ab_bin = np.column_stack([1.0 - _p_ab, _p_ab])
    _P_cmp_bin = np.column_stack([1.0 - _p1, _p1])
    _diff, _ci = cluster_boot_diff(_target, _P_ab_bin, _P_cmp_bin, _gd_va,
                                   metric=lambda yy, PP: bin_auc(yy, PP[:, 1]),
                                   B=20 if SMOKE else 200, seed=SEED)
    _pair_boot_rows.append({"comparison": f"AntiBooster minus {_name}", "AUC difference": _diff,
                            "95% group-bootstrap CI": str(_ci.tolist())})
print("Paired group-bootstrap differences on decisive validation rows:")
display(pd.DataFrame(_pair_boot_rows).set_index("comparison").round(4))
if ab.loss_history_:
    print(f"AntiBooster paired logistic loss: {ab.loss_history_[0]:.5f} -> {ab.loss_history_[-1]:.5f} "
          f"over {len(ab.loss_history_)} objective evaluations")
print(f"AntiBooster fit={_antiboost_fit_s:.1f}s; predict both orientations={_antiboost_pred_s:.1f}s; "
      f"plain fit={_plain_fit_s:.1f}s; SMOKE={SMOKE}; subsample=1.0")

# Reuse the explicitly named invariant hierarchy from cell 93; never fall back to Section 2's h.
if "_hier" not in globals():
    raise RuntimeError("Run Section 3 research cell 93 first so _hier is available.")
_hier_models = _hier
if not isinstance(_hier_models, tuple) or len(_hier_models) != 4:
    raise TypeError("cell 93 _hier must contain decisive head, tie head, scaler, and logistic model")
_m_dec, _m_tie, _hier_scaler, _hier_lr = _hier_models
if not hasattr(_m_dec, "predict_proba") or not hasattr(_m_tie, "predict_proba"):
    raise TypeError("_hier decisive and tie components must be fitted probabilistic classifiers")
_S_anti_va = sym_block(_anti_Xva)
_pdec_anti, _ptie_anti = _binary_p1(_m_dec, _S_anti_va), _binary_p1(_m_tie, _S_anti_va)
if roc_auc_score(_anti_yva < 2, _pdec_anti) <= 0.5:
    raise AssertionError("cell 93 decisive head must exceed chance AUC on current validation rows")
_nondec_anti = _anti_yva >= 2
if roc_auc_score(_anti_yva[_nondec_anti] == 2, _ptie_anti[_nondec_anti]) <= 0.5:
    raise AssertionError("cell 93 tie head must exceed chance AUC on non-decisive validation rows")
_pA_all = ab.p_A(_anti_Xva)
_P_ab4 = np.column_stack([_pdec_anti*_pA_all, _pdec_anti*(1-_pA_all),
                          (1-_pdec_anti)*_ptie_anti, (1-_pdec_anti)*(1-_ptie_anti)])
_P_ab4_sw = np.column_stack([_binary_p1(_m_dec, sym_block(swap_features(_anti_Xva))) * ab.p_A(swap_features(_anti_Xva)),
                             _binary_p1(_m_dec, sym_block(swap_features(_anti_Xva))) * (1-ab.p_A(swap_features(_anti_Xva))),
                             (1-_binary_p1(_m_dec, sym_block(swap_features(_anti_Xva)))) * _binary_p1(_m_tie, sym_block(swap_features(_anti_Xva))),
                             (1-_binary_p1(_m_dec, sym_block(swap_features(_anti_Xva)))) * (1-_binary_p1(_m_tie, sym_block(swap_features(_anti_Xva))))])
assert np.allclose(_P_ab4.sum(axis=1), 1, atol=1e-8)
assert invariance_score(_P_ab4, _P_ab4_sw) < 1e-6

# Canonicalisation: deterministic antisymmetric tie-break handles score == 0 consistently.
_score_fn = lambda X: anti_scaler.transform(X[ANTI_COLS]) @ sym_lr.coef_.ravel()
_fit_t0 = time.perf_counter()
_canon_model = canon_fit(lambda: _experiment_booster(SEED, SMOKE), _anti_Xtr, _anti_ytr, _score_fn)
_canon_fit_s = time.perf_counter() - _fit_t0
_score_flip, _canon_scores = _canonical_flip(_anti_Xva, _score_fn)
_P_canon = canon_predict_proba(_canon_model, _anti_Xva, _score_fn)
_P_canon_sw = canon_predict_proba(_canon_model, swap_features(_anti_Xva), _score_fn)
assert np.allclose(_P_canon.sum(axis=1), 1, atol=1e-8)
assert invariance_score(_P_canon, _P_canon_sw) < 1e-6

# Report full validation metrics when available; include Prompt 1 results without refitting them.
_full_rows = []
_full_probs = {"AntiBooster hierarchy": _P_ab4, "Canonical booster": _P_canon}
_full_inv = {"AntiBooster hierarchy": invariance_score(_P_ab4, _P_ab4_sw),
             "Canonical booster": invariance_score(_P_canon, _P_canon_sw)}
if "_exp_probs" in globals():
    # Reuse prior probabilities only when their rows align with this validation view.
    for _ref_name, _ref_P in _exp_probs.items():
        if len(_ref_P) == len(_anti_yva) and (not SMOKE or
                ("_iva" in globals() and np.array_equal(_iva, _anti_iva))):
            _full_probs[f"Prompt 1: {_ref_name}"] = _ref_P
            _full_inv[f"Prompt 1: {_ref_name}"] = (0.0 if _ref_name == "base + TTA" else np.nan)
        elif len(_ref_P) == len(y_val):
            _full_probs[f"Prompt 1: {_ref_name}"] = _ref_P[_anti_iva] if SMOKE else _ref_P
            _full_inv[f"Prompt 1: {_ref_name}"] = (0.0 if _ref_name == "base + TTA" else np.nan)
        else:
            print(f"Skipping Prompt 1 reference {_ref_name}: saved predictions do not align with this validation sample.")
for _name, _P in _full_probs.items():
    _full_rows.append({"model": _name, **evaluate(_anti_yva, _P),
                       "invariance": _full_inv.get(_name, np.nan)})
_full_table = pd.DataFrame(_full_rows).set_index("model")
display(_full_table.round(4))
_best_exact = max(["AntiBooster hierarchy", "Canonical booster"],
                  key=lambda name: _full_table.loc[name, "macro_auc"])
print(f"Highest validation macro-AUC among the two exact-invariant candidates: {_best_exact} "
      f"({_full_table.loc[_best_exact, 'macro_auc']:.4f}).")

# Paired group-bootstrap intervals distinguish the two exact-invariant candidates and compare them to TTA.
_ci_rows = []
_base_tta_name = "Prompt 1: base + TTA"
if _base_tta_name in _full_probs:
    _candidate_names = ["AntiBooster hierarchy", "Canonical booster"]
    for _candidate in _candidate_names:
        _diff, _ci = cluster_boot_diff(_anti_yva, _full_probs[_candidate], _full_probs[_base_tta_name],
                                       _anti_gva, B=20 if SMOKE else 200, seed=SEED)
        _ci_rows.append({"comparison": f"{_candidate} minus base + TTA", "macro-AUC difference": _diff,
                         "95% group-bootstrap CI": str(_ci.tolist())})
    _diff, _ci = cluster_boot_diff(_anti_yva, _full_probs["AntiBooster hierarchy"],
                                   _full_probs["Canonical booster"], _anti_gva,
                                   B=20 if SMOKE else 200, seed=SEED)
    _ci_rows.append({"comparison": "AntiBooster hierarchy minus Canonical booster",
                     "macro-AUC difference": _diff, "95% group-bootstrap CI": str(_ci.tolist())})
    print("Paired group-bootstrap macro-AUC differences on the current validation rows:")
    display(pd.DataFrame(_ci_rows).set_index("comparison").round(4))
else:
    print("Prompt 1 base + TTA probabilities are unavailable/alignment-mismatched; multiclass paired CIs skipped.")

_canon_near = float(np.mean(np.abs(_canon_scores) <= 1e-8))
_canon_exact = float(np.mean(_canon_scores == 0.0))
print(f"Canonical score near-zero share (|score|<=1e-8): {_canon_near:.4%}; exact-zero share: {_canon_exact:.4%}")
print(f"Canonical fit={_canon_fit_s:.1f}s; orientation ties use first nonzero antisymmetric feature; "
      "all-zero antisymmetric rows are unchanged by swapping.")

print(f"AntiBooster/canonicalization cell elapsed: {time.perf_counter() - _anti_cell_t0:.1f}s")
