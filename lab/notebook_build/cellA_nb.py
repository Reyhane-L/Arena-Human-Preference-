def discretize(train_values, values, max_bins=8):
    edges = np.unique(np.quantile(train_values, np.linspace(0, 1, max_bins + 1)[1:-1]))
    return np.searchsorted(edges, values, side="right")


B_all = np.column_stack([discretize(resp.loc[rtr, f], resp[f]) for f in RESP_FEATS])
N_BINS = B_all.max(axis=0) + 1


class CategoricalNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, B, y, n_bins=None):
        B, y = np.asarray(B), np.asarray(y)
        self.n_classes_ = int(y.max()) + 1
        self.n_bins_ = B.max(axis=0) + 1 if n_bins is None else np.asarray(n_bins)
        n_c = np.bincount(y, minlength=self.n_classes_).astype(float)            # n_c
        self.class_log_prior_ = np.log(n_c / n_c.sum())
        self.feature_log_prob_ = []                                              # one (n_classes, V_j) table per feature
        Y = np.eye(self.n_classes_)[y]                                           # (n, C) one-hot, so counts are one matmul
        with np.errstate(divide="ignore"):                                       # alpha = 0 keeps log 0 = -inf on purpose
            for j, V in enumerate(self.n_bins_):
                counts = Y.T @ np.eye(int(V))[B[:, j]]                           # n_{c,j,v}: (C, V_j)
                denom = n_c[:, None] + self.alpha * V                            # n_c + alpha * V_j
                self.feature_log_prob_.append(np.log(counts + self.alpha) - np.log(denom))
        return self

    def joint_log_likelihood(self, B):
        B = np.asarray(B)
        jll = np.tile(self.class_log_prior_, (len(B), 1))
        for j, table in enumerate(self.feature_log_prob_):
            jll = jll + table[:, B[:, j]].T                                      # log P(x_j = v_j | c) for every row
        return jll

    def predict(self, B):
        return self.joint_log_likelihood(B).argmax(axis=1)
