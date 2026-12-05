# Section 3 research experiment: custom mirrored-split classification tree.
# Uses the 20k train-only Xs_train/ys_train sample; validation rows only for evaluation.
import inspect
import importlib.metadata as _metadata
from collections import deque

_mirror_t0 = time.perf_counter()

# Report active runtime versions and split-related exposed parameters; optional libs are never installed here.
def _mirror_pkg_version(dist):
    try:
        return _metadata.version(dist)
    except _metadata.PackageNotFoundError:
        return "not installed"

_mirror_lib_rows = []
for _dist, _label, _module, _cls in [
    ("scikit-learn", "sklearn DecisionTreeClassifier", "sklearn.tree", "DecisionTreeClassifier"),
    ("scikit-learn", "sklearn HistGradientBoostingClassifier", "sklearn.ensemble", "HistGradientBoostingClassifier"),
    ("lightgbm", "LightGBM LGBMClassifier", "lightgbm", "LGBMClassifier"),
    ("xgboost", "XGBoost XGBClassifier", "xgboost", "XGBClassifier"),
    ("catboost", "CatBoost CatBoostClassifier", "catboost", "CatBoostClassifier"),
]:
    _ver = _mirror_pkg_version(_dist)
    try:
        _mod = __import__(_module, fromlist=[_cls])
        _model_cls = getattr(_mod, _cls)
        try:
            _sig_params = list(inspect.signature(_model_cls).parameters)
        except (TypeError, ValueError):
            _sig_params = []
        try:
            _instance_params = list(_model_cls().get_params(deep=False))
        except Exception:
            _instance_params = []
        _visible = sorted(set(_sig_params + _instance_params))
        _relevant = [x for x in _visible if any(t in x.lower() for t in
                     ("mirror", "antisym", "monoton", "interaction", "grow_policy", "symmetric"))]
        _documented_relevant = {
            "scikit-learn": ["monotonic_cst"],
            "lightgbm": ["monotone_constraints"],
            "xgboost": ["monotone_constraints"],
            "catboost": ["grow_policy (SymmetricTree)"],
        }.get(_dist, [])
        _mirror_lib_rows.append({"library/model": _label, "version": _ver,
                                 "relevant exposed parameter names": ", ".join(_relevant) or "none found",
                                 "relevant documented parameter": ", ".join(_documented_relevant) or "none noted",
                                 "mirrored-split parameter found": any("mirror" in x.lower() or "antisym" in x.lower() for x in _visible)})
    except Exception as _e:
        _mirror_lib_rows.append({"library/model": _label, "version": _ver,
                                 "relevant exposed parameter names": f"unavailable ({type(_e).__name__})"})
print("Runtime library/API audit (official docs summarized in the preceding markdown cell):")
display(pd.DataFrame(_mirror_lib_rows).set_index("library/model"))


def _mirror_gini(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    proportions = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    impurity = 1.0 - np.square(proportions).sum(axis=-1)
    return np.where(np.squeeze(total, axis=-1) > 0, impurity, 0.0)


def _mirror_sym(counts):
    return 0.5 * (counts + counts[..., SWAP_PERM])


class MirrorTree:
    """Four-class tree with swap-symmetric nodes and paired antisymmetric splits."""
    def __init__(self, anti_idx, sym_idx, max_depth=6, min_samples_leaf=50,
                 max_fit_seconds=180.0):
        self.anti = np.asarray(anti_idx, dtype=int)
        self.sym = set(int(i) for i in sym_idx)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_samples_leaf)
        self.max_fit_seconds = float(max_fit_seconds)
        if self.min_leaf < 1 or self.max_depth < 0 or self.max_fit_seconds <= 0:
            raise ValueError("invalid depth, min_samples_leaf, or time limit")

    def _check_time(self):
        if time.perf_counter() - self._fit_t0 > self.max_fit_seconds:
            raise TimeoutError(f"MirrorTree fit exceeded {self.max_fit_seconds:.0f}s limit")

    def fit(self, X, y):
        # Float64 avoids threshold rounding onto observed values from float32 inputs.
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=int)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must be nonempty aligned matrix/vector inputs")
        if not np.isfinite(X).all():
            raise ValueError("MirrorTree requires finite features")
        if not np.isin(y, np.arange(K)).all():
            raise ValueError("labels must be integers 0..3")
        if len(self.anti) == 0 or np.any(self.anti < 0) or np.any(self.anti >= X.shape[1]):
            raise ValueError("anti_idx must contain valid feature positions")
        if len(np.unique(self.anti)) != len(self.anti):
            raise ValueError("anti_idx must not contain duplicates")
        if any(j < 0 or j >= X.shape[1] for j in self.sym) or self.sym.intersection(self.anti):
            raise ValueError("symmetric and antisymmetric feature positions must be valid and disjoint")
        if self.sym.union(set(self.anti.tolist())) != set(range(X.shape[1])):
            raise ValueError("anti_idx and sym_idx must partition all feature positions")
        self.n_features_in_ = X.shape[1]
        self._fit_t0 = time.perf_counter()
        self.root_search_s_ = np.nan
        self.root_ = self._grow(X, y, oriented=False, depth=0)
        self.fit_s_ = time.perf_counter() - self._fit_t0
        return self

    def _best_ordinary(self, x, Y, symmetric_children):
        n = len(x)
        if n < 2:
            return None
        order = np.argsort(x, kind="stable")
        xs, sorted_Y = x[order], Y[order]
        cumulative = np.cumsum(sorted_Y, axis=0)
        nl = np.arange(1, n)
        left, right = cumulative[:-1], cumulative[-1] - cumulative[:-1]
        if symmetric_children:
            left, right = _mirror_sym(left), _mirror_sym(right)
        weighted_impurity = nl * _mirror_gini(left) + (n - nl) * _mirror_gini(right)
        valid = ((xs[1:] > xs[:-1]) & (nl >= self.min_leaf) & ((n - nl) >= self.min_leaf))
        if not valid.any():
            return None
        i = int(np.argmin(np.where(valid, weighted_impurity, np.inf)))
        threshold = float(xs[i] + (xs[i + 1] - xs[i]) / 2.0)
        return float(weighted_impurity[i]), threshold

    def _best_mirror(self, d, Y):
        n = len(d)
        abs_d = np.abs(d)
        order = np.argsort(-abs_d, kind="stable")
        abs_sorted, sorted_Y, signs = abs_d[order], Y[order], d[order]
        positive = np.cumsum(sorted_Y * (signs > 0)[:, None], axis=0)
        negative = np.cumsum(sorted_Y * (signs < 0)[:, None], axis=0)
        c_oriented = positive + negative[:, SWAP_PERM]
        c_middle = sorted_Y.sum(axis=0) - positive - negative
        n_oriented = np.arange(1, n + 1)
        n_middle = n - n_oriented
        next_abs = np.r_[abs_sorted[1:], -1.0]
        weighted_impurity = (n_oriented * _mirror_gini(c_oriented) +
                             n_middle * _mirror_gini(_mirror_sym(c_middle)))
        valid = ((abs_sorted > 0) & (abs_sorted > next_abs) &
                 (n_oriented >= self.min_leaf) &
                 ((n_middle == 0) | (n_middle >= self.min_leaf)))
        if not valid.any():
            return None
        i = int(np.argmin(np.where(valid, weighted_impurity, np.inf)))
        threshold = float(abs_sorted[i] + (max(next_abs[i], 0.0) - abs_sorted[i]) / 2.0)
        return float(weighted_impurity[i]), threshold

    @staticmethod
    def _leaf(counts, oriented):
        counts = np.asarray(counts, dtype=float)
        if not oriented:
            counts = _mirror_sym(counts)
        total = counts.sum()
        if total <= 0:
            raise ValueError("cannot make a leaf with no class mass")
        return {"leaf": counts / total}

    def _grow(self, X, y, oriented, depth):
        self._check_time()
        n = len(y)
        Y = np.eye(K, dtype=float)[y]
        counts = Y.sum(axis=0)
        if depth >= self.max_depth or n < 2 * self.min_leaf or np.count_nonzero(counts) == 1:
            if depth == 0:
                self.root_search_s_ = time.perf_counter() - self._fit_t0
            return self._leaf(counts, oriented)
        parent_impurity = n * _mirror_gini(counts if oriented else _mirror_sym(counts))
        best = None
        for feature in range(X.shape[1]):
            self._check_time()
            if oriented or feature in self.sym:
                result = self._best_ordinary(X[:, feature], Y, symmetric_children=not oriented)
                kind = "ordinary" if oriented else "symmetric"
            else:
                result = self._best_mirror(X[:, feature], Y)
                kind = "mirror"
            if result is not None and (best is None or result[0] < best[0]):
                best = (result[0], kind, feature, result[1])
        if depth == 0:
            self.root_search_s_ = time.perf_counter() - self._fit_t0
        if best is None or parent_impurity - best[0] <= 1e-12:
            return self._leaf(counts, oriented)
        _, kind, feature, threshold = best
        if kind in ("ordinary", "symmetric"):
            left_mask = X[:, feature] <= threshold
            return {"kind": kind, "feat": feature, "thr": threshold,
                    "left": self._grow(X[left_mask], y[left_mask], oriented, depth + 1),
                    "right": self._grow(X[~left_mask], y[~left_mask], oriented, depth + 1)}

        d = X[:, feature]
        positive, negative = d > threshold, d < -threshold
        middle = np.abs(d) <= threshold
        zero = d == 0
        # The strict positive/negative tests ensure zero differences always route to the symmetric middle child.
        if np.any(zero & (positive | negative)) or np.any(zero & ~middle):
            raise AssertionError("d == 0 must route to the symmetric child")
        Xneg = X[negative].copy()
        Xneg[:, self.anti] *= -1.0
        Xoriented = np.vstack([X[positive], Xneg])
        y_oriented = np.concatenate([y[positive], SWAP_PERM[y[negative]]])
        node = {"kind": "mirror", "feat": feature, "thr": threshold,
                "orient": self._grow(Xoriented, y_oriented, oriented=True, depth=depth + 1)}
        if middle.any():
            node["mid"] = self._grow(X[middle], y[middle], oriented=False, depth=depth + 1)
        else:
            # Validation can contain unseen values inside this interval; give them a symmetric fallback.
            node["mid"] = self._leaf(counts, oriented=False)
        return node

    def _predict(self, node, X, out, indices):
        if "leaf" in node:
            out[indices] = node["leaf"]
            return
        feature, threshold = node["feat"], node["thr"]
        if node["kind"] in ("ordinary", "symmetric"):
            left = X[indices, feature] <= threshold
            self._predict(node["left"], X, out, indices[left])
            self._predict(node["right"], X, out, indices[~left])
            return
        d = X[indices, feature]
        ip = indices[d > threshold]
        iminus = indices[d < -threshold]
        imid = indices[np.abs(d) <= threshold]
        izero = indices[d == 0]
        if len(izero) and (not np.isin(izero, imid).all() or np.isin(izero, ip).any() or np.isin(izero, iminus).any()):
            raise AssertionError("d == 0 must route to the symmetric child")
        if len(ip):
            self._predict(node["orient"], X, out, ip)
        if len(iminus):
            Xswap = X[iminus].copy()
            Xswap[:, self.anti] *= -1.0
            sub = np.zeros((len(iminus), K), dtype=float)
            self._predict(node["orient"], Xswap, sub, np.arange(len(iminus)))
            out[iminus] = sub[:, SWAP_PERM]
        if len(imid):
            self._predict(node["mid"], X, out, imid)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("prediction matrix must be finite and match the fitted feature count")
        out = np.zeros((len(X), K), dtype=float)
        self._predict(self.root_, X, out, np.arange(len(X)))
        return out

    def n_leaves(self, node=None):
        node = self.root_ if node is None else node
        if node is None:
            return 0
        if "leaf" in node:
            return 1
        return sum(self.n_leaves(node.get(key)) for key in ("left", "right", "orient", "mid") if node.get(key) is not None)

    def split_summary(self):
        """Return root split and first mirrored split found in breadth-first order."""
        root = self.root_
        def describe(node):
            if node is None or "leaf" in node:
                return None
            return {"kind": node["kind"], "feature_index": int(node["feat"]),
                    "threshold": float(node["thr"])}
        first_mirror = None
        queue = deque([root])
        while queue:
            node = queue.popleft()
            if node is None or "leaf" in node:
                continue
            if node["kind"] == "mirror" and first_mirror is None:
                first_mirror = describe(node)
            for key in ("left", "right", "orient", "mid"):
                if node.get(key) is not None:
                    queue.append(node[key])
        return describe(root), first_mirror


# Recheck the vectorized mirror split search against an intentionally simple candidate loop.
def _naive_mirror_best(d, y, min_leaf):
    Y = np.eye(K, dtype=float)[np.asarray(y, dtype=int)]
    levels = np.unique(np.abs(d))[::-1]          # descending: levels[j + 1] is the next LOWER |d| level
    best = None
    for j, value in enumerate(levels):
        if value <= 0:
            continue
        lower = levels[j + 1] if j + 1 < len(levels) else 0.0
        threshold = float(value + (lower - value) / 2.0)
        positive, negative = d > threshold, d < -threshold
        middle = np.abs(d) <= threshold
        n_oriented, n_middle = int(positive.sum() + negative.sum()), int(middle.sum())
        if n_oriented < min_leaf or (n_middle and n_middle < min_leaf):
            continue
        c_oriented = np.bincount(y[positive], minlength=K) + np.bincount(SWAP_PERM[y[negative]], minlength=K)
        c_middle = _mirror_sym(Y[middle].sum(axis=0))
        impurity = n_oriented * _mirror_gini(c_oriented) + n_middle * _mirror_gini(c_middle)
        if best is None or impurity < best[0]:
            best = (float(impurity), threshold)
    return best

_rng_mirror = np.random.default_rng(SEED + 801)
_mirror_checker = MirrorTree(anti_idx=[0], sym_idx=[1], min_samples_leaf=5)
for _rep in range(30):
    _d_tie = _rng_mirror.integers(-4, 5, size=120).astype(np.float64)
    _y_tie = _rng_mirror.integers(0, K, size=120)
    _Y_tie = np.eye(K, dtype=float)[_y_tie]
    _fast = _mirror_checker._best_mirror(_d_tie, _Y_tie)
    _slow = _naive_mirror_best(_d_tie, _y_tie, min_leaf=5)
    assert (_fast is None) == (_slow is None)
    if _fast is not None:
        assert np.isclose(_fast[0], _slow[0], atol=1e-10, rtol=0)
        assert np.isclose(_fast[1], _slow[1], atol=1e-12, rtol=0)
print("Mirror split vectorized-vs-naive test passed on 30 tied-|d| synthetic cases.")

# Whole-group smoke subset or the notebook's fixed 20k train-only scratch sample.
if SMOKE:
    _tree_tr_idx = _smoke_group_indices(g_train, y_train, 2000, SEED + 802)
    _tree_va_idx = _smoke_group_indices(g_val, y_val, 1200, SEED + 803)
    _tree_Xtr, _tree_ytr = X_train.iloc[_tree_tr_idx], y_train[_tree_tr_idx]
    _tree_Xva, _tree_yva, _tree_gva = X_val.iloc[_tree_va_idx], y_val[_tree_va_idx], g_val[_tree_va_idx]
    _tree_boot_B = 20
else:
    _tree_Xtr, _tree_ytr = Xs_train, np.asarray(ys_train, dtype=int)
    _tree_Xva, _tree_yva, _tree_gva = X_val, np.asarray(y_val, dtype=int), np.asarray(g_val)
    _tree_boot_B = 200

_tree_cols = list(_tree_Xtr.columns)
if _tree_cols != list(_tree_Xva.columns):
    raise ValueError("train and validation feature columns must have identical order")
_tree_anti_names = list(ANTI_COLS)
_tree_sym_names = list(SYM_COLS) + list(CTX_COLS)
if (set(_tree_anti_names) & set(_tree_sym_names) or
        set(_tree_anti_names) | set(_tree_sym_names) != set(_tree_cols) or
        len(_tree_anti_names) + len(_tree_sym_names) != len(_tree_cols)):
    raise ValueError("ANTI_COLS and SYM_COLS+CTX_COLS must partition the feature columns")
_tree_ai = [_tree_cols.index(c) for c in _tree_anti_names]
_tree_si = [_tree_cols.index(c) for c in _tree_sym_names]
_tree_Xtr_np = _tree_Xtr.to_numpy(dtype=np.float64)
_tree_Xva_np = _tree_Xva.to_numpy(dtype=np.float64)
_tree_Xva_sw = swap_features(_tree_Xva).to_numpy(dtype=np.float64)
assert len(_tree_Xtr_np) == len(_tree_ytr)
assert len(_tree_Xva_np) == len(_tree_yva) == len(_tree_gva)
assert np.array_equal(_tree_Xtr.columns, _tree_Xva.columns)
print(f"MirrorTree rows: train={len(_tree_ytr):,}, validation={len(_tree_yva):,}, features={len(_tree_cols)}; "
      f"SMOKE={SMOKE}; bootstrap B={_tree_boot_B}")


def _tree_leaf_count(model):
    if hasattr(model, "n_leaves"):
        return int(model.n_leaves())
    def count(node):
        if "proba" in node:
            return 1
        return count(node["left"]) + count(node["right"])
    return count(model.tree_)


def _tree_metrics_row(name, y, P, Ps, model, fit_s, predict_s, depth, root, first_mirror):
    P, Ps = np.asarray(P, dtype=float), np.asarray(Ps, dtype=float)
    if P.shape != (len(y), K) or not np.allclose(P.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError(f"{name}: invalid four-class probability shape/order")
    row = {"model": name, "depth": depth, "macro_auc": macro_auc(y, P),
           "accuracy": float(accuracy_score(y, P.argmax(axis=1))),
           "macro_f1": float(f1_score(y, P.argmax(axis=1), labels=np.arange(K), average="macro", zero_division=0)),
           "log_loss": float(log_loss(y, P, labels=np.arange(K))),
           "invariance": invariance_score(P, Ps), "leaves": _tree_leaf_count(model),
           "fit_s": fit_s, "predict_s (both orders)": predict_s,
           "root_kind": root["kind"] if root else "leaf",
           "root_feature": _tree_cols[root["feature_index"]] if root else "",
           "root_threshold": root["threshold"] if root else np.nan,
           "first_mirror_feature": _tree_cols[first_mirror["feature_index"]] if first_mirror else "",
           "first_mirror_threshold": first_mirror["threshold"] if first_mirror else np.nan}
    row.update({f"auc_{LABELS[c]}": float(roc_auc_score(y == c, P[:, c])) for c in range(K)})
    return row


_tree_depths = (3, 5, 7)
_tree_rows, _tree_predictions, _tree_models = [], {}, {}
_tree_failed = False
_tree_feature_mappings = {}
for _depth in _tree_depths:
    # Custom mirrored-split tree.
    _mirror_model = MirrorTree(_tree_ai, _tree_si, max_depth=_depth, min_samples_leaf=50,
                               max_fit_seconds=180.0)
    try:
        _mirror_model.fit(_tree_Xtr_np, _tree_ytr)
    except TimeoutError as _e:
        print(f"Stopped at depth={_depth}: {_e}. No later fits were attempted.")
        _tree_failed = True
        break
    _t_pred = time.perf_counter()
    _Pm = _mirror_model.predict_proba(_tree_Xva_np)
    _Pms = _mirror_model.predict_proba(_tree_Xva_sw)
    _mirror_pred_s = time.perf_counter() - _t_pred
    _mirror_inv = invariance_score(_Pm, _Pms)
    assert _mirror_inv < 1e-9, f"MirrorTree validation invariance failed at depth {_depth}: {_mirror_inv}"
    _root, _first_mirror = _mirror_model.split_summary()
    _tree_rows.append(_tree_metrics_row(f"MirrorTree depth={_depth}", _tree_yva, _Pm, _Pms,
                                        _mirror_model, _mirror_model.fit_s_, _mirror_pred_s,
                                        _depth, _root, _first_mirror))
    _tree_predictions[f"MirrorTree depth={_depth}"] = (_Pm, _Pms)
    _tree_models[f"MirrorTree depth={_depth}"] = _mirror_model
    _tree_feature_mappings[_depth] = (_root, _first_mirror)
    print(f"MirrorTree depth={_depth}: root search={_mirror_model.root_search_s_:.1f}s, "
          f"fit={_mirror_model.fit_s_:.1f}s, predict={_mirror_pred_s:.1f}s, leaves={_mirror_model.n_leaves()}")

    # Ordinary scratch tree on the same original train rows and its TTA probabilities.
    _ordinary_fit_t = time.perf_counter()
    _ordinary = DecisionTree(max_depth=_depth, min_samples_leaf=50, seed=SEED).fit(_tree_Xtr_np, _tree_ytr)
    _ordinary_fit_s = time.perf_counter() - _ordinary_fit_t
    _t_pred = time.perf_counter()
    _Po = _ordinary.predict_proba(_tree_Xva_np)
    _Pos = _ordinary.predict_proba(_tree_Xva_sw)
    _ordinary_pred_s = time.perf_counter() - _t_pred
    _ordinary_tta = tta(_Po, _Pos)
    _ordinary_tta_sw = tta(_Pos, _Po)
    assert invariance_score(_ordinary_tta, _ordinary_tta_sw) < 1e-9
    _root_o = _ordinary.tree_
    _root_summary_o = ({"kind": "ordinary", "feature_index": int(_root_o["feature"]),
                        "threshold": float(_root_o["threshold"])} if "proba" not in _root_o else None)
    _tree_rows.append(_tree_metrics_row(f"ordinary depth={_depth}", _tree_yva, _Po, _Pos,
                                        _ordinary, _ordinary_fit_s, _ordinary_pred_s,
                                        _depth, _root_summary_o, None))
    _tree_rows.append(_tree_metrics_row(f"ordinary + TTA depth={_depth}", _tree_yva, _ordinary_tta,
                                        _ordinary_tta_sw, _ordinary, _ordinary_fit_s,
                                        _ordinary_pred_s, _depth, _root_summary_o, None))
    _tree_predictions[f"ordinary depth={_depth}"] = (_Po, _Pos)
    _tree_predictions[f"ordinary + TTA depth={_depth}"] = (_ordinary_tta, tta(_Pos, _Po))
    _tree_models[f"ordinary depth={_depth}"] = _ordinary

    # Ordinary scratch tree trained on duplicated (original + swapped) training rows.
    _dup_X, _dup_y = augment_swap(_tree_Xtr, _tree_ytr, "duplicate")
    _dup_X_np = _dup_X.to_numpy(dtype=np.float64)
    _dup_fit_t = time.perf_counter()
    _ordinary_dup = DecisionTree(max_depth=_depth, min_samples_leaf=50, seed=SEED).fit(_dup_X_np, _dup_y)
    _ordinary_dup_fit_s = time.perf_counter() - _dup_fit_t
    _t_pred = time.perf_counter()
    _Pdup = _ordinary_dup.predict_proba(_tree_Xva_np)
    _Pdups = _ordinary_dup.predict_proba(_tree_Xva_sw)
    _dup_pred_s = time.perf_counter() - _t_pred
    _dup_tta = tta(_Pdup, _Pdups)
    _dup_root = _ordinary_dup.tree_
    _dup_root_summary = ({"kind": "ordinary", "feature_index": int(_dup_root["feature"]),
                          "threshold": float(_dup_root["threshold"])} if "proba" not in _dup_root else None)
    _tree_rows.append(_tree_metrics_row(f"duplicated ordinary depth={_depth}", _tree_yva, _Pdup, _Pdups,
                                        _ordinary_dup, _ordinary_dup_fit_s, _dup_pred_s,
                                        _depth, _dup_root_summary, None))
    _tree_rows.append(_tree_metrics_row(f"duplicated ordinary + TTA depth={_depth}", _tree_yva, _dup_tta,
                                        tta(_Pdups, _Pdup), _ordinary_dup, _ordinary_dup_fit_s,
                                        _dup_pred_s, _depth, _dup_root_summary, None))
    _tree_predictions[f"duplicated ordinary depth={_depth}"] = (_Pdup, _Pdups)
    _tree_predictions[f"duplicated ordinary + TTA depth={_depth}"] = (_dup_tta, tta(_Pdups, _Pdup))
    _tree_models[f"duplicated ordinary depth={_depth}"] = _ordinary_dup

_tree_results = pd.DataFrame(_tree_rows)
if len(_tree_results):
    print("MirrorTree and matched ordinary-tree validation results:")
    display(_tree_results.set_index("model").round(4))

    # Paired prompt-cluster bootstrap against ordinary tree + TTA at the same depth.
    _tree_boot_rows = []
    for _depth in _tree_depths:
        _ref_name = f"ordinary + TTA depth={_depth}"
        if _ref_name not in _tree_predictions:
            continue
        _P_ref = _tree_predictions[_ref_name][0]
        for _name, (_P_cmp, _Ps_cmp) in _tree_predictions.items():
            if _name.endswith(f"depth={_depth}") and _name != _ref_name:
                _diff, _ci = cluster_boot_diff(np.asarray(_tree_yva), np.asarray(_P_cmp),
                                               np.asarray(_P_ref), np.asarray(_tree_gva),
                                               B=_tree_boot_B, seed=SEED)
                _tree_boot_rows.append({"comparison": f"{_name} minus {_ref_name}",
                                        "macro-AUC difference": _diff,
                                        "95% paired group-bootstrap CI": str(_ci.tolist())})
    print("Paired prompt-cluster bootstrap differences versus ordinary + TTA (same depth):")
    display(pd.DataFrame(_tree_boot_rows).set_index("comparison").round(4))

    _split_rows = []
    for _depth, (_root, _fm) in _tree_feature_mappings.items():
        for _label, _node in (("root", _root), ("first mirror split", _fm)):
            _split_rows.append({"depth": _depth, "split": _label,
                                "kind": _node["kind"] if _node else "none",
                                "feature": _tree_cols[_node["feature_index"]] if _node else "",
                                "threshold": _node["threshold"] if _node else np.nan})
    print("Selected MirrorTree root and first mirror split by depth:")
    display(pd.DataFrame(_split_rows).set_index(["depth", "split"]).round(6))
print(f"Mirrored-split experiment elapsed: {time.perf_counter() - _mirror_t0:.1f}s | "
      f"completed_depths={list(_tree_feature_mappings)} | timed_out={_tree_failed}")
