# ===== FINAL METHOD (frozen 2026-12-01; see FROZEN_PIPELINE.json) =====
# Regularised LightGBM (extra_trees, min_child_samples=300, lambda=10, lr=0.02), 5 seeds, A/B test-time averaging,
# 3 competition-shifted columns dropped, trained on TRAIN + VALIDATION with the tree count chosen by grouped early
# stopping (refit with best_iter / 0.85 trees), and decision weights fixed from out-of-fold predictions (Stage 1).
# All selection used training-only grouped CV; nothing below is tuned on the test set or the leaderboard.
import os, json, hashlib, platform, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit

SHIFTED = ["user_tokens", "assistant_tokens_total", "assistant_token_ratio"]
N_SEEDS = 5
ES_HOLDOUT = 0.15
ES_PATIENCE = 100

LGB_PARAMS = dict(objective="multiclass", n_estimators=4000, learning_rate=0.02, num_leaves=31,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=2, verbose=-1,
                  extra_trees=True, min_child_samples=300, reg_lambda=10.0)

# Stage 1 (results/stage1_cv_trainval.json -> final_weights_raw): tuned on the 5-seed OOF of train+val.
FINAL_WEIGHTS = [1.0, 0.9955047366910887, 2.0090311238977194, 2.4553495704394916]   # = Stage 1 final_weights_raw / raw[0] (rounded: 1, 0.9955, 2.009, 2.4553)


def final_model_seed(s):
    """Seed rule of the final fit (distinct from the CV fold seeds on purpose)."""
    return SEED + 1000 * s


def matrix_md5(X):
    return hashlib.md5(np.ascontiguousarray(X.to_numpy(dtype="float32")).tobytes()).hexdigest()


class FinalModel:
    """Five LightGBM models, symmetrised. proba_fn is the notebook-style callable."""

    def __init__(self, models, columns, swap_fn, swap_perm, meta):
        self.models, self.columns, self.swap_fn, self.swap_perm, self.meta = models, columns, swap_fn, np.asarray(swap_perm), meta

    def _select(self, X):
        missing = [c for c in self.columns if c not in X.columns]
        assert not missing, f"missing feature columns: {missing[:5]}"
        return X[self.columns]                       # drops SHIFTED, fixes order

    def proba_fn(self, X):
        Xs = self._select(X)
        Xw = self._select(self.swap_fn(X))
        P = np.zeros((len(X), K))
        for m in self.models:
            P += (m.predict_proba(Xs) + m.predict_proba(Xw)[:, self.swap_perm]) / 2
        P /= len(self.models)
        return P


def fit_final(X_train, y_train, groups_train, X_val, y_val, groups_val, swap_fn, swap_perm,
              n_seeds=N_SEEDS, params=None, log=print):
    """Frozen training procedure on train + validation. `params` is only for smoke tests (never for the real run)."""
    params = LGB_PARAMS if params is None else params
    X = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
    y = np.concatenate([np.asarray(y_train), np.asarray(y_val)])
    g = np.concatenate([np.asarray(groups_train), np.asarray(groups_val)])
    assert len(X) == len(y) == len(g)
    cols = [c for c in X.columns if c not in SHIFTED]
    X = X[cols]
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=ES_HOLDOUT, random_state=SEED).split(X, y, g))
    models, per_seed = [], []
    for s in range(n_seeds):
        rs = final_model_seed(s)
        t0 = time.time()
        es = lgb.LGBMClassifier(random_state=rs, **params).fit(
            X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(ES_PATIENCE, verbose=False)])
        n = int(round(es.best_iteration_ / (1 - ES_HOLDOUT)))
        m = lgb.LGBMClassifier(random_state=rs, **{**params, "n_estimators": n}).fit(X, y)
        models.append(m)
        per_seed.append({"seed_index": s, "random_state": rs, "es_best_iter": int(es.best_iteration_),
                         "refit_trees": n, "seconds": round(time.time() - t0, 1)})
        log(per_seed[-1])
    meta = {"n_rows": int(len(y)), "class_counts": np.bincount(y, minlength=K).tolist(), "columns": cols,
            "matrix_md5": matrix_md5(X), "per_seed": per_seed, "lgb_params": params,
            "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__}}
    return FinalModel(models, cols, swap_fn, swap_perm, meta)


def save_model(fm, outdir, weights):
    """Persist everything needed to reproduce / reload the final model (no test data involved)."""
    os.makedirs(outdir, exist_ok=True)
    for i, m in enumerate(fm.models):
        m.booster_.save_model(os.path.join(outdir, f"final_lgb_seed{i}.txt"))
    json.dump({**fm.meta, "weights": [float(w) for w in weights]}, open(os.path.join(outdir, "final_model_meta.json"), "w"), indent=1)


def my_method(X_train, y_train, X_val, y_val, groups_train, groups_val=None):
    """Notebook-compatible entry point (cell 171 signature + groups_val).
    Trains on train + validation and returns (proba_fn, weights). In the notebook, groups_val defaults to `g_val`."""
    g = globals()
    if groups_val is None:
        groups_val = g["g_val"]                     # notebook global (prompt groups of the validation split)
    fm = fit_final(X_train, y_train, groups_train, X_val, y_val, groups_val,
                   swap_fn=g["swap_features"], swap_perm=g["SWAP_PERM"])
    my_method.fitted = fm
    return fm.proba_fn, np.asarray(FINAL_WEIGHTS)

t0 = time.time()
my_proba, my_weights = my_method(X_train, y_train, X_val, y_val, g_train, g_val)
my_fit = time.time() - t0
# NOTE: the validation rows are part of the training data here, so this line is IN-SAMPLE and is NOT validation evidence.
# The honest estimate of this method is the grouped out-of-fold macro-F1 on train+val (0.3766, CI 0.3733-0.3799).
print("in-sample (validation rows were used for training):", {k: round(v, 4) for k, v in evaluate(y_val, my_proba(X_val), apply_weights(my_proba(X_val), my_weights)).items()})
print("trees per seed:", [(s["es_best_iter"], s["refit_trees"]) for s in my_method.fitted.meta["per_seed"]], "| fit seconds:", round(my_fit))
save_model(my_method.fitted, os.path.join(WORK_DIR, "final_model"), my_weights)   # models, seeds, tree counts, weights, versions
