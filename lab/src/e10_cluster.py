"""E10 (approved 2026-12-02): transductive prompt-cluster features (A1) and shift-motivated block drops (C1).

Protocol (fixed before running):
  * TRAIN rows only, grouped 5-fold CV (make_folds, SEED 42) - identical folds to E1-E9. No validation, no test.
  * Model = frozen recipe (stage1_cv_trainval.fit_recipe: comboA, grouped 15% ES -> refit best/0.85), TTA.
  * Seeds 0 and 1 for every arm (model_seed rule of Stage 1); arms compared on the seed-averaged OOF, paired.
  * Cluster features never use labels or prompt_group. A row's cluster features are computed only from the
    unlabeled rows of the "file" it belongs to. In CV the file is the row's own fold (~13k rows), so training rows
    and held-out rows are featurised the same way, and a held-out row never sees training-fold rows.
  * Fingerprint = hash of all raw prompt_* and cat_* columns (prompt_group excluded).
  * Robustness: held-out predictions are also produced with features computed in a 2-fold "file" (~26k rows,
    about the competition file's size) to measure sensitivity to file size.
usage: python e10_cluster.py ARM [ARM ...]     |   --report
"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import Data, SEED, K, LABELS
from harness import make_folds, tta_proba, RESULTS
from stage1_cv_trainval import fit_recipe, model_seed
from e3_pair_features import SHIFTED

CLU_VARS = ["sum_has_refusal", "sum_is_near_empty", "sum_is_truncated", "min_token_count", "max_token_count",
            "sum_repetition_density", "absd_token_count"]


def fingerprint(raw):
    cols = sorted(c for c in raw.columns if c.startswith(("prompt_", "cat_")) and c != "prompt_group")
    return pd.util.hash_pandas_object(raw[cols], index=False).to_numpy()


def cluster_features(fp, X, mode):
    """Leave-one-out cluster statistics within ONE file. fp: fingerprints, X: feature frame (same rows)."""
    s = pd.Series(fp)
    n = s.map(s.value_counts()).to_numpy() - 1                        # number of OTHER rows with the same prompt fingerprint
    out = {"clu_n_other": np.log1p(n)}
    if mode == "full":
        V = X.reindex(columns=[c for c in CLU_VARS if c != "absd_token_count"]).copy()
        V["absd_token_count"] = X["d_token_count"].abs()
        for c in CLU_VARS:
            tot = V[c].groupby(fp).transform("sum").to_numpy()
            loo = np.where(n > 0, (tot - V[c].to_numpy()) / np.maximum(n, 1), np.nan)
            out[f"clu_loo_{c}"] = loo
        out["clu_dev_min_token"] = X["min_token_count"].to_numpy() - out["clu_loo_min_token_count"]
        out["clu_dev_sum_refusal"] = X["sum_has_refusal"].to_numpy() - out["clu_loo_sum_has_refusal"]
    return pd.DataFrame(out, index=X.index).astype("float32")


def file_features(fp, X, files, mode):
    """Compute cluster features separately inside each file (list of row-index arrays)."""
    parts = [cluster_features(fp[ix], X.iloc[ix], mode).set_axis(X.index[ix]) for ix in files]
    return pd.concat(parts).loc[X.index]


BLOCKS = None


def arms(D, X):
    cols = list(X.columns)
    ds = [c for c in cols if c.split("_", 1)[0] in ("d", "sum", "min", "max") and c.split("_", 1)[1].startswith("ds_")]
    glob = [c for c in cols if c in ("bold_total", "emphasis_intensity", "total_headers", "header_depth_score",
                                     "total_list_items", "ordered_ratio", "unordered_ratio")]
    cat = [c for c in cols if c.startswith("cat_")]
    return {"base": ([], None), "A1_count": ([], "count"), "A1_full": ([], "full"),
            "C1_no_global": (glob, None), "C1_no_ds": (ds, None), "C1_no_cat": (cat, None),
            "C1_no_global_ds": (glob + ds, None)}


if __name__ == "__main__":
    D = Data(sys.argv[1] if sys.argv[1].endswith(".parquet") else "data/slim.parquet")
    args = [a for a in sys.argv[1:] if not a.endswith(".parquet")]
    X, y, g = D.train(); X = X.drop(columns=SHIFTED)
    raw = D.df[D.is_train].reset_index(drop=True)
    fp = fingerprint(raw)
    folds = make_folds(y, g)
    A = arms(D, X)
    if args[0] == "--blocks":
        print({k: (len(v[0]), v[1]) for k, v in A.items()}); print(A["C1_no_ds"][0][:12]); sys.exit()
    for arm in args:
        drop, mode = A[arm]
        Xa = X.drop(columns=drop)
        if mode:
            F1 = file_features(fp, Xa, [te for _, te in folds], mode)                     # file = own fold
            F2 = file_features(fp, Xa, [np.concatenate([folds[i][1], folds[(i + 1) % 5][1]]) for i in range(0, 5, 2)][:2]
                               + [folds[4][1]], mode)                                       # alt: ~26k files (folds 0+1, 2+3, 4)
            Xa1, Xa2 = pd.concat([Xa, F1], axis=1), pd.concat([Xa, F2], axis=1)
        else:
            Xa1 = Xa2 = Xa
        for s in (0, 1):
            path = os.path.join(RESULTS, f"oof_e10_{arm}_seed{s}.npz")
            if os.path.exists(path):
                print("cached", path); continue
            P = np.zeros((len(y), K)); P2 = np.zeros((len(y), K)); meta = []
            for f, (tr, te) in enumerate(folds):
                t0 = time.time()
                m, it, n = fit_recipe(Xa1.iloc[tr], y[tr], g[tr], model_seed(s, f))
                P[te] = tta_proba(m, Xa1.iloc[te], [c for c in D.ANTI_COLS if c in Xa1.columns])
                if mode:
                    P2[te] = tta_proba(m, Xa2.iloc[te], [c for c in D.ANTI_COLS if c in Xa2.columns])
                meta.append({"fold": f, "es": it, "trees": n, "s": round(time.time() - t0)})
                print(arm, s, meta[-1], flush=True)
            np.savez_compressed(path, P=P, P_alt=P2, meta=json.dumps(meta), n_features=Xa1.shape[1])
