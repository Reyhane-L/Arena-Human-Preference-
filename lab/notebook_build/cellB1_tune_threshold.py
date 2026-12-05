def tune_threshold(y, p, grid=np.linspace(0.02, 0.98, 49)):
    """Threshold from `grid` with the highest F1 = 2TP / (2TP + FP + FN) (0 when the denominator is 0).
    Vectorised over thresholds and rows; ties go to the smallest threshold."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p, dtype=float)
    grid = np.asarray(grid, dtype=float)
    pred = p[None, :] >= grid[:, None]                  # (n_thresholds, n_rows)
    tp = (pred & y[None, :]).sum(axis=1)
    fp = pred.sum(axis=1) - tp
    fn = y.sum() - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(len(grid)), where=denom > 0)
    return float(grid[np.argmax(f1)])
