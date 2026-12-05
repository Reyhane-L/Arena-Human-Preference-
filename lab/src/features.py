"""Exact replica of the notebook's protocol and Part-1 features (cells 7, 8, 12, 14, 19, 22, 24).

Loads the slim parquet (features + winner + prompt_group, no text) and rebuilds X_all with the same
261 columns in the same order. Nothing here reads the test split's labels.
"""
import itertools
import numpy as np
import pandas as pd

SEED = 42
LABELS = ["model_a", "model_b", "tie", "both_bad"]
K = 4
SWAP_PERM = np.array([1, 0, 2, 3])
GLOBAL_COLS = ["bold_total", "emphasis_intensity", "total_headers", "header_depth_score", "total_list_items",
               "ordered_ratio", "unordered_ratio", "assistant_tokens_total", "user_tokens", "assistant_token_ratio"]


def make_grouped_split(groups, seed=SEED, fractions=(0.70, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    unique_groups = rng.permutation(np.unique(groups))
    n_train = int(fractions[0] * len(unique_groups))
    n_val = int(fractions[1] * len(unique_groups))
    label = pd.Series("test", index=unique_groups)
    label.iloc[:n_train] = "train"
    label.iloc[n_train:n_train + n_val] = "val"
    return pd.Series(groups).map(label).to_numpy()


def paired_columns(frame):
    columns = set(frame.columns)
    pairs = []
    for a_col in frame.columns:
        if a_col.startswith("dataset_a_"):
            suffix = a_col[len("dataset_a_"):]; b_col = "dataset_b_" + suffix; name = "ds_" + suffix
        elif a_col.startswith("a_"):
            suffix = a_col[len("a_"):]; b_col = "b_" + suffix; name = suffix
        else:
            continue
        if b_col in columns and pd.api.types.is_numeric_dtype(frame[a_col]) and pd.api.types.is_numeric_dtype(frame[b_col]):
            pairs.append((a_col, b_col, name))
    return pairs


def build_pair_features(frame, pairs):
    anti, symmetric = {}, {}
    for a_col, b_col, name in pairs:
        la = np.log1p(frame[a_col].astype(float).clip(lower=0).fillna(0))
        lb = np.log1p(frame[b_col].astype(float).clip(lower=0).fillna(0))
        anti[f"d_{name}"] = la - lb
        symmetric[f"sum_{name}"] = la + lb
        symmetric[f"min_{name}"] = np.minimum(la, lb)
        symmetric[f"max_{name}"] = np.maximum(la, lb)
    return pd.DataFrame(anti, index=frame.index), pd.DataFrame(symmetric, index=frame.index)


def context_features(frame, top_languages):
    out = {}
    for col in frame.columns:
        if (col.startswith("prompt_") or col.startswith("cat_") or col in GLOBAL_COLS) \
                and pd.api.types.is_numeric_dtype(frame[col]):
            out[col] = np.log1p(frame[col].astype(float).clip(lower=0).fillna(0))
    for script in ["latin", "cyrillic", "cjk", "arabic", "other"]:
        out[f"prompt_script={script}"] = (frame["prompt_script"] == script).astype(float)
    for lang in top_languages:
        out[f"prompt_lang={lang}"] = (frame["prompt_primary_language"] == lang).astype(float)
    return pd.DataFrame(out, index=frame.index)


def language_match_features(frame):
    a_match = (frame["a_primary_language"] == frame["prompt_primary_language"]).astype(float)
    b_match = (frame["b_primary_language"] == frame["prompt_primary_language"]).astype(float)
    anti = pd.DataFrame({"d_lang_match_prompt": a_match - b_match}, index=frame.index)
    sym = pd.DataFrame({"sum_lang_match_prompt": a_match + b_match,
                        "ab_same_language": (frame["a_primary_language"] == frame["b_primary_language"]).astype(float),
                        "ab_same_script": (frame["a_script"] == frame["b_script"]).astype(float)}, index=frame.index)
    return anti, sym


class Data:
    """Holds df, labels, groups, split masks, X_all and the column blocks."""

    def __init__(self, path):
        df = pd.read_parquet(path)
        df = df.drop(columns=[c for c in ("model_a", "model_b") if c in df.columns])
        df["split"] = make_grouped_split(df["prompt_group"].to_numpy())
        self.df = df
        self.y_all = df["winner"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
        self.groups_all = df["prompt_group"].to_numpy()
        self.is_train, self.is_val, self.is_test = (df["split"].to_numpy() == s for s in ("train", "val", "test"))
        for a, b in itertools.combinations(("train", "val", "test"), 2):
            assert not set(self.groups_all[df["split"] == a]) & set(self.groups_all[df["split"] == b])
        feat_frame = df.drop(columns=["winner", "split"])
        self.PAIRS = paired_columns(feat_frame)
        self.TOP_LANGUAGES = df.loc[self.is_train, "prompt_primary_language"].value_counts().index[:10].tolist()
        self.X_all = self.featurize(feat_frame)
        XA_pair_cols = [f"d_{n}" for _, _, n in self.PAIRS]
        self.ANTI_COLS = XA_pair_cols + ["d_lang_match_prompt"]
        XS_cols = [f"{p}_{n}" for _, _, n in self.PAIRS for p in ("sum", "min", "max")]
        self.SYM_COLS = XS_cols + ["sum_lang_match_prompt", "ab_same_language", "ab_same_script"]
        self.CTX_COLS = [c for c in self.X_all.columns if c not in set(self.ANTI_COLS) | set(self.SYM_COLS)]
        self.columns = list(self.X_all.columns)

    def featurize(self, frame, columns=None):
        XA_p, XS_p = build_pair_features(frame, self.PAIRS)
        XA_l, XS_l = language_match_features(frame)
        X_c = context_features(frame, self.TOP_LANGUAGES)
        X = pd.concat([XA_p, XA_l, XS_p, XS_l, X_c], axis=1).astype("float32")
        return X if columns is None else X[columns]

    # protocol accessors -------------------------------------------------------------
    def train(self):
        m = self.is_train
        return self.X_all[m].reset_index(drop=True), self.y_all[m], self.groups_all[m]

    def val(self):
        m = self.is_val
        return self.X_all[m].reset_index(drop=True), self.y_all[m], self.groups_all[m]
    def trainval(self):
        """Train + validation rows (approved 2026-11-30 for the final refit and its OOF decision weights)."""
        m = self.is_train | self.is_val
        return self.X_all[m].reset_index(drop=True), self.y_all[m], self.groups_all[m], self.is_val[m]
    # NOTE: no test accessor on purpose. Test is only read by the final-report step.


def swap_features(X, anti_cols):
    Xs = X.copy()
    Xs[anti_cols] = -Xs[anti_cols]
    return Xs


def swap_labels(y):
    return SWAP_PERM[np.asarray(y)]
